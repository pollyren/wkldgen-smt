"""
Pool of candidate vectors for each public cluster, with each candidate's exact RC precomputed so Z3
never has to reason about distances. Candidates come from a Gaussian fitted to the cluster, drawn in
mirror pairs around a center so a pair averages to that center, and from gradient descent on RC for
targets the random samples miss. Every candidate is rounded to integers, kept inside the base's
bounding box and kept only if it lands in its cluster with the given margin
"""
import numpy as np

from stats import relative_contrast, nearest_cluster

SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def sq_dists(Q, C, budget=20_000_000):
    """Exact float64 squared distances between rows of Q and rows of C

    Works in row chunks so large inputs (e.g. 1M base vectors against 100 centroids) don't need a
    huge temporary array

    Args:
        Q: query vectors, shape (n, d)
        C: centroids or other vectors, shape (m, d)
        budget: rough number of floats allowed per chunk
    Returns:
        array of shape (n, m) with squared distances
    """
    Q, C = np.asarray(Q), np.asarray(C)
    step = max(1, budget // max(1, C.size))
    if len(Q) <= step:
        return ((Q[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return np.concatenate([((Q[s:s + step, None, :] - C[None, :, :]) ** 2).sum(-1)
                           for s in range(0, len(Q), step)])


def in_cell(X, C, c, margin):
    """Check which rows of X are closer to centroid c than to any other centroid by at least margin

    Args:
        X: points to test, shape (n, d)
        C: all centroids
        c: index of the target centroid
        margin: required gap in squared distance
    Returns:
        boolean array of length n
    """
    d2 = sq_dists(X, C)
    own = d2[:, c].copy()
    d2[:, c] = np.inf
    return d2.min(1) - own >= margin


class Pool:
    """Candidate vectors for all public clusters, with their RC, cluster, mirror partner and owner"""

    def __init__(self, D, C, k, margin, seed=0):
        """Fit a Gaussian to each public cluster and start with an empty pool

        Args:
            D: public base vectors
            C: public centroids
            k: neighbour rank used for RC
            margin: required cluster membership gap in squared distance
            seed: random seed
        """
        self.D, self.C, self.k, self.margin = D, C, k, margin
        self.rng = np.random.default_rng(seed)
        self.lo, self.hi = D.min(0), D.max(0)
        # per-cluster mean and covariance cholesky factor, with a small ridge so the factor exists
        lab = nearest_cluster(D, C)
        self.mean, self.chol = [], []
        for c in range(len(C)):
            X = D[lab == c]
            cov = np.cov(X.T) + 1e-6 * np.eye(D.shape[1])
            self.mean.append(X.mean(0))
            self.chol.append(np.linalg.cholesky(cov))
        # trace of each covariance, the expected squared length of an unscaled offset
        self.trace = [float((L ** 2).sum()) for L in self.chol]
        self.X = np.zeros((0, D.shape[1]))
        self.rc = np.zeros(0)
        self.cell = np.zeros(0, dtype=int)
        self.partner = np.zeros(0, dtype=int)
        self.owner = np.zeros(0, dtype=int)     # pairing that sampled it, -1 for the initial pool
        self.tag = -1

    def ids(self, c):
        """Ids of all candidates in public cluster c"""
        return np.nonzero(self.cell == c)[0]

    def offsets(self, c, m, center, scales):
        """Draw Gaussian offsets from cluster c's covariance, clipped so center +- z stays in the box

        Args:
            c: public cluster id
            m: number of offsets
            center: point the offsets are taken around
            scales: scale factors to choose from, each jittered by +-10%
        Returns:
            array of shape (m, d) with the offsets
        """
        s = self.rng.choice(scales, size=(m, 1)) * self.rng.uniform(0.9, 1.1, size=(m, 1))
        Z = self.rng.standard_normal((m, self.D.shape[1])) @ self.chol[c].T * s
        # clip symmetrically so both mirror points stay inside, plain clipping at the box would
        # push the many near-zero SIFT coordinates upward
        room = np.maximum(np.minimum(center - self.lo, self.hi - center), 0.0)
        return np.clip(Z, -room, room)

    def shell_scale(self, c, center, spread, iters=20, rel=0.02):
        """Find a scale whose clipped offsets have median squared length close to spread

        Args:
            c: public cluster id
            center: point the offsets are taken around
            spread: target squared distance from center
            iters: maximum number of refinement rounds
            rel: relative tolerance on the median
        Returns:
            the scale s
        """
        s = np.sqrt(spread / self.trace[c])
        # clipping shrinks large offsets the most, so the first guess falls short and needs a few
        # rounds of overcorrection, capped so a saturated box doesn't blow up s
        for _ in range(iters):
            z2 = np.median((self.offsets(c, 300, center, (s,)) ** 2).sum(1))
            if abs(z2 - spread) <= rel * spread:
                break
            s *= min(np.sqrt(spread / max(z2, 1e-9)) ** 1.5, 4.0)
        return s

    def sample(self, c, m, center=None, scales=SCALES):
        """Draw mirror pairs around a center and add the ones that land in cluster c

        Args:
            c: public cluster id
            m: number of pairs to draw
            center: pair center, the cluster mean by default
            scales: scale factors for the offsets
        Returns:
            ids of the added candidates
        """
        center = self.mean[c] if center is None else center
        Z = self.offsets(c, m, center, scales)
        # SIFT vectors are non-negative integers, so round and keep them in the box
        Xp = np.clip(np.round(center + Z), self.lo, self.hi)
        Xm = np.clip(np.round(center - Z), self.lo, self.hi)
        kp, km = in_cell(Xp, self.C, c, self.margin), in_cell(Xm, self.C, c, self.margin)
        X = np.vstack([Xp[kp], Xm[km]])
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        start = len(self.X)
        # link mirror pairs that both survive, a lone survivor gets partner -1
        pos_p = np.full(m, -1)
        pos_p[kp] = start + np.arange(kp.sum())
        pos_m = np.full(m, -1)
        pos_m[km] = start + kp.sum() + np.arange(km.sum())
        partner = np.concatenate([pos_m[kp], pos_p[km]])
        self.X = np.vstack([self.X, X])
        self.rc = np.concatenate([self.rc, relative_contrast(X, self.D, self.k)])
        self.cell = np.concatenate([self.cell, np.full(len(X), c)])
        self.partner = np.concatenate([self.partner, partner])
        self.owner = np.concatenate([self.owner, np.full(len(X), self.tag)])
        return np.arange(start, len(self.X))

    def compatible(self, c, rc_target, eps):
        """Ids in cluster c whose RC is within relative tolerance eps of rc_target"""
        ids = self.ids(c)
        return ids[np.abs(self.rc[ids] - rc_target) <= eps * rc_target]

    def sample_targeted(self, c, rc_targets, eps, need, center=None, spread=None, near=None,
                        batch=500, max_batches=20, min_batches=0):
        """Sample in batches until every target RC has enough compatible candidates in cluster c

        Args:
            c: public cluster id
            rc_targets: RCs that need candidates
            eps: relative RC tolerance
            need: candidates wanted per target
            center: pair center, the cluster mean by default
            spread: if set, scale offsets so points land near this squared distance from center
            near: if set, also draw small offsets with per-coordinate std about near
            batch: pairs per batch
            max_batches: batch budget
            min_batches: batches to draw before checking whether to stop
        Returns:
            number of candidates added
        """
        scales = SCALES
        # put the samples on the cluster's spread shell, which is where the spread constraint wants them
        if spread:
            s0 = self.shell_scale(c, center, spread)
            scales = tuple(s0 * f for f in (0.8, 0.9, 1.0, 1.1, 1.2))
        # small offsets close to center, for a query that has no mirror partner
        if near:
            s1 = near * np.sqrt(self.D.shape[1] / self.trace[c])
            scales = scales + tuple(s1 * f for f in (0.5, 1.0, 2.0))
        added = 0
        for b in range(max_batches):
            if b >= min_batches and all(len(self.compatible(c, r, eps)) >= need for r in rc_targets):
                break
            added += len(self.sample(c, batch, center=center, scales=scales))
        return added

    def add_pairs(self, c, Xp, Xm):
        """Add mirror pairs where both points are in cluster c

        Args:
            c: public cluster id
            Xp: first point of each pair
            Xm: mirror point of each pair
        Returns:
            ids of the added candidates
        """
        keep = in_cell(Xp, self.C, c, self.margin) & in_cell(Xm, self.C, c, self.margin)
        Xp, Xm = Xp[keep], Xm[keep]
        if len(Xp) == 0:
            return np.zeros(0, dtype=int)
        start, m = len(self.X), len(Xp)
        X = np.vstack([Xp, Xm])
        self.X = np.vstack([self.X, X])
        self.rc = np.concatenate([self.rc, relative_contrast(X, self.D, self.k)])
        self.cell = np.concatenate([self.cell, np.full(2 * m, c)])
        self.partner = np.concatenate([self.partner, start + m + np.arange(m), start + np.arange(m)])
        self.owner = np.concatenate([self.owner, np.full(2 * m, self.tag)])
        return np.arange(start, len(self.X))

    def add_singles(self, c, X, targets=None, eps=None):
        """Add unpaired points that are in cluster c, optionally only those near a target RC

        Args:
            c: public cluster id
            X: points to add
            targets: if given, keep only points whose RC is within eps of one of these
            eps: relative RC tolerance for targets
        Returns:
            ids of the added candidates
        """
        X = np.unique(X[in_cell(X, self.C, c, self.margin)], axis=0)
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        rc = relative_contrast(X, self.D, self.k)
        if targets is not None:
            keep = (np.abs(rc[:, None] - targets[None, :]) <= eps * targets[None, :]).any(1)
            X, rc = X[keep], rc[keep]
            if len(X) == 0:
                return np.zeros(0, dtype=int)
        start = len(self.X)
        self.X = np.vstack([self.X, X])
        self.rc = np.concatenate([self.rc, rc])
        self.cell = np.concatenate([self.cell, np.full(len(X), c)])
        self.partner = np.concatenate([self.partner, np.full(len(X), -1)])
        self.owner = np.concatenate([self.owner, np.full(len(X), self.tag)])
        return np.arange(start, len(self.X))

    def drop(self, tag):
        """Remove every candidate sampled under a given owner tag

        Used for a pairing that was given up, since its candidates were drawn around that
        pairing's target and are of little use to others

        Args:
            tag: owner tag to remove
        Returns:
            array mapping each old id to its id after the drop, -1 if removed
        """
        keep = self.owner != tag
        new_id = np.full(len(self.X), -1)
        new_id[keep] = np.arange(keep.sum())
        part = self.partner[keep]
        self.X, self.rc, self.cell, self.owner = self.X[keep], self.rc[keep], self.cell[keep], self.owner[keep]
        # renumber partners, a partner that was removed becomes -1
        self.partner = np.where(part >= 0, new_id[np.maximum(part, 0)], -1)
        return new_id

    def rc_grad(self, X):
        """Exact RC of each row of X over the full base, and its gradient

        With RC = m / r, m the mean distance to the base and r the distance to the k-th nearest
        base vector, grad RC = (grad m - RC grad r) / r. It is piecewise smooth since the k-th
        neighbour changes as x moves

        Args:
            X: points, shape (n, d)
        Returns:
            (rc, grad) with shapes (n,) and (n, d)
        """
        # cache the base norms, every descent step calls this
        if not hasattr(self, "dd"):
            self.dd = (self.D ** 2).sum(1)
        N = len(self.D)
        dist = np.sqrt(np.maximum((X ** 2).sum(1)[:, None] + self.dd[None, :] - 2.0 * X @ self.D.T, 1e-12))
        m = dist.mean(1)
        kk = np.argpartition(dist, self.k - 1, axis=1)[:, self.k - 1]
        r = dist[np.arange(len(X)), kk]
        rc = m / r
        # grad m is the mean of unit vectors from each base point, grad r the unit vector from the k-th one
        W = 1.0 / dist
        gm = (X * W.sum(1, keepdims=True) - W @ self.D) / N
        gr = (X - self.D[kk]) / r[:, None]
        return rc, (gm - rc[:, None] * gr) / r[:, None]

    def descend(self, c, rc_target, center, partner_targets=None, spread=None, eps=0.05,
                chains=24, steps=150, mirror=True):
        """Run gradient descent on RC to make candidates for a target the random samples miss

        By default it works on mirror pairs (x, 2*center - x). The loss pushes x to rc_target, the
        mirror to the nearest of partner_targets, and keeps x within twice the spread of center.
        Each chain's best rounded point (or pair) is added to the pool

        Args:
            c: public cluster id
            rc_target: RC that x should hit
            center: pair center
            partner_targets: RCs the mirror point may hit, rc_target by default
            spread: if set, penalise points farther than twice this squared distance from center
            eps: relative RC tolerance
            chains: number of descent chains
            steps: maximum steps per chain
            mirror: if False, descend on single points with no mirror partner
        Returns:
            ids of the added candidates
        """
        pt = np.asarray(partner_targets if partner_targets is not None and len(partner_targets)
                        else [rc_target], dtype=float)
        # box that keeps both x and its mirror inside the data range
        lo = np.maximum(self.lo, 2 * center - self.hi)
        hi = np.minimum(self.hi, 2 * center - self.lo)

        if not mirror:
            lo, hi = self.lo, self.hi

        def loss(X):
            """Loss and gradient for each row of X"""
            n = len(X)
            # single points, RC error plus the spread penalty
            if not mirror:
                rx, gx = self.rc_grad(X)
                ex = (rx - rc_target) / rc_target
                L, G = ex ** 2, 2 * ex[:, None] * gx / rc_target
                if spread:
                    hs = np.maximum(((X - center) ** 2).sum(1) / spread - 2, 0)
                    L = L + 0.1 * hs ** 2
                    G = G + (0.4 * hs / spread)[:, None] * (X - center)
                return L, G
            # pairs, x is scored against its own target and the mirror against the closest partner
            # target, with slack of eps/2 for the mirror
            rc, g = self.rc_grad(np.vstack([X, 2 * center - X]))
            rx, gx, rm, gm = rc[:n], g[:n], rc[n:], g[n:]
            ex = (rx - rc_target) / rc_target
            em_all = np.abs(rm[:, None] - pt) / pt
            jstar = em_all.argmin(1)
            hm = np.maximum(em_all[np.arange(n), jstar] - eps / 2, 0)
            L = ex ** 2 + hm ** 2
            G = 2 * ex[:, None] * gx / rc_target
            # the mirror moves opposite to x, hence the minus sign
            sgn = np.sign(rm - pt[jstar]) / pt[jstar]
            G -= 2 * (hm * sgn)[:, None] * gm
            if spread:
                hs = np.maximum(((X - center) ** 2).sum(1) / spread - 2, 0)
                L = L + 0.1 * hs ** 2
                G += (0.4 * hs / spread)[:, None] * (X - center)
            return L, G

        def valid(X):
            """In the box and in cluster c, and for pairs the mirror is in cluster c too"""
            inbox = ((X >= lo) & (X <= hi)).all(1) & in_cell(X, self.C, c, self.margin)
            return inbox & in_cell(2 * center - X, self.C, c, self.margin) if mirror else inbox

        # start from the closest-RC pairs centred on center, topped up with fresh gaussian samples
        ids = self.ids(c)
        ok = [j for j in ids if not mirror or (self.partner[j] >= 0
              and np.abs(self.X[j] + self.X[self.partner[j]] - 2 * center).max() <= 2)]
        starts = self.X[np.array(ok)[np.argsort(np.abs(self.rc[ok] - rc_target))[:chains // 2]]] \
            if ok else np.zeros((0, self.D.shape[1]))
        fresh = center + self.offsets(c, 4 * chains, center, (0.25, 0.5, 0.75))
        fresh = fresh[valid(fresh)][:chains - len(starts)]
        X = np.vstack([starts, fresh]).astype(float)
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        L, G = loss(X)
        best_X = np.round(X)
        best_L = loss(best_X)[0]
        best_L[~valid(best_X)] = np.inf
        eta = np.full(len(X), 0.02 * np.sqrt(self.trace[c]))
        # normalised steps projected onto the box, since SIFT has many zero coordinates and
        # unprojected steps keep leaving the box and stall, a step is taken only if it stays valid
        # and lowers the loss, and the step length grows on success and shrinks on failure
        for _ in range(steps):
            gn = np.linalg.norm(G, axis=1, keepdims=True)
            P = np.clip(X - eta[:, None] * G / np.maximum(gn, 1e-12), lo, hi)
            LP, GP = loss(P)
            take = valid(P) & (LP < L)
            X[take], L[take], G[take] = P[take], LP[take], GP[take]
            eta = np.where(take, eta * 1.3, eta * 0.5)
            R = np.round(X)                                     # score the rounded points exactly
            LR = loss(R)[0]
            LR[~valid(R)] = np.inf
            better = LR < best_L
            best_X[better], best_L[better] = R[better], LR[better]
            if np.all(best_L < (eps / 2) ** 2) or np.all(eta < 0.25):
                break
        keep = np.isfinite(best_L)
        if not mirror:
            return self.add_singles(c, best_X[keep])
        return self.add_pairs(c, best_X[keep], 2 * center - best_X[keep])

    def descend_targets(self, c, targets, center, spread=None, eps=0.05, chains=8, steps=100,
                        shell=False, block=16, jitter=32, radial=0.3, step=0.05):
        """Run gradient descent on single points aimed at several RCs at once, then jitter the hits

        Used for the RCs named in an unsat core. All chains run as one batch on the integer grid,
        so each step costs one pass over the base and every iterate is already an exact candidate.
        Each hit is jittered into neighbours so Z3 has enough choice to meet the spread

        Args:
            c: public cluster id
            targets: RCs to aim at
            center: point the spread is measured from
            spread: target squared distance from center, or None
            eps: relative RC tolerance
            chains: chains per target
            steps: maximum steps
            shell: keep points near the spread shell instead of just within twice the spread
            block: rows per rc_grad call, to bound memory
            jitter: neighbours drawn per hit
            radial: max relative radial move of a neighbour away from or towards center
            step: scale of the Gaussian part of a neighbour's offset
        Returns:
            ids of the added candidates
        """
        t = np.repeat(np.asarray(targets, dtype=float), chains)
        n = len(t)
        lo, hi = self.lo, self.hi

        def grad(X, tt):
            """Loss, gradient and RC for each row of X against its target in tt"""
            out_rc, out_g = np.empty(len(X)), np.empty_like(X)
            for s in range(0, len(X), block):
                out_rc[s:s + block], out_g[s:s + block] = self.rc_grad(X[s:s + block])
            e = (out_rc - tt) / tt
            L, G = e ** 2, 2 * e[:, None] * out_g / tt[:, None]
            if spread and shell:                               # stay near the spread shell
                d = ((X - center) ** 2).sum(1) / spread - 1
                h = np.sign(d) * np.maximum(np.abs(d) - 0.3, 0)
                L, G = L + h ** 2, G + (4 * h / spread)[:, None] * (X - center)
            elif spread:                                       # stay within twice the spread
                h = np.maximum(((X - center) ** 2).sum(1) / spread - 2, 0)
                L, G = L + 0.1 * h ** 2, G + (0.4 * h / spread)[:, None] * (X - center)
            return L, G, out_rc

        def valid(X):
            """In the box and in cluster c"""
            return ((X >= lo) & (X <= hi)).all(1) & in_cell(X, self.C, c, self.margin)

        # starting points, half the pool's closest-RC points and half fresh gaussian offsets, on the
        # spread shell when shell is set (the spread was in the core)
        ids = self.ids(c)
        scales = (self.shell_scale(c, center, spread),) if shell and spread else (0.25, 0.5, 0.75)
        fresh = np.round(center + self.offsets(c, 4 * n, center, scales))
        fresh = fresh[valid(fresh)]
        X = np.zeros((n, self.D.shape[1]))
        ok = np.zeros(n, dtype=bool)
        from_pool = np.zeros(n, dtype=bool)
        for q, tq in enumerate(targets):
            rows = np.arange(q * chains, (q + 1) * chains)
            near = ids[np.argsort(np.abs(self.rc[ids] - tq))[:chains // 2]] if len(ids) else []
            pick = list(self.X[near]) + list(fresh[q * chains: (q + 1) * chains - len(near)])
            if pick:
                X[rows[:len(pick)]] = np.array(pick)
                ok[rows[:len(pick)]] = True
                from_pool[rows[:len(near)]] = True
        X, t, from_pool = X[ok], t[ok], from_pool[ok]
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        X0 = X.copy()

        L, G, rc = grad(X, t)
        eta = np.full(len(X), 0.02 * np.sqrt(self.trace[c]))
        active = np.ones(len(X), dtype=bool)
        hit = np.abs(rc - t) <= eps / 2 * t
        active &= ~hit
        # rounded steps on the active chains, a chain drops out once it hits its target within eps/2
        # or its step length falls below 0.5
        for _ in range(steps):
            a = np.nonzero(active)[0]
            if len(a) == 0:
                break
            gn = np.linalg.norm(G[a], axis=1, keepdims=True)
            P = np.clip(np.round(X[a] - eta[a, None] * G[a] / np.maximum(gn, 1e-12)), lo, hi)
            LP, GP, rcP = grad(P, t[a])
            take = valid(P) & (LP < L[a])
            ta = a[take]
            X[ta], L[ta], G[ta], rc[ta] = P[take], LP[take], GP[take], rcP[take]
            eta[a] = np.where(take, eta[a] * 1.3, eta[a] * 0.5)
            hit = np.abs(rc - t) <= eps / 2 * t
            active &= ~hit & (eta >= 0.5)
        # chains that started from the pool and never moved would only add duplicates
        good = (np.abs(rc - t) <= eps * t) & (~from_pool | (X != X0).any(1))
        hits = X[np.abs(rc - t) <= eps * t]
        if len(hits) == 0:
            return np.zeros(0, dtype=int)
        # jitter each hit radially and keep the neighbours whose exact RC is on target
        H = np.repeat(hits, jitter, axis=0)
        u = self.rng.uniform(-radial, radial, size=(len(H), 1))
        Z = self.rng.standard_normal(H.shape) @ self.chol[c].T * step
        J = np.clip(np.round(H + u * (H - center) + Z), lo, hi)
        new = np.vstack([X[good], J])
        return self.add_singles(c, new, targets=np.asarray(targets, dtype=float), eps=eps)

    def save(self, path):
        """Save the pool's arrays to an .npz file at path"""
        np.savez(path, X=self.X, rc=self.rc, cell=self.cell, partner=self.partner, owner=self.owner)

    def load(self, path):
        """Load the pool's arrays from an .npz file at path"""
        z = np.load(path)
        self.X, self.rc, self.cell, self.partner = z["X"], z["rc"], z["cell"], z["partner"]
        # pools saved without owners count as the initial pool
        self.owner = z["owner"] if "owner" in z else np.full(len(self.X), -1)
