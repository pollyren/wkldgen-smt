"""Step 2: pick one pool candidate per private query for one mapped pair (private cluster a, public cluster c)

Each mapped pair is solved on its own because private clusters never share a public cluster. The main
entry point is select_exact, which encodes RC compatibility and the exact spread as a pseudo-Boolean
problem for Z3 (QF_FD), with assumption literals so an unsat core names the queries or the spread that
failed. The function select is a variant that pins the queries' mean to a box around a centre mu and
builds it from mirror pairs of the pool
"""
import time

import numpy as np
import z3

PAIR_BUDGET = 300
SPREAD_STEPS = 50


def select(a, query_ids, rc_targets, pool, c, mu, spread, mean_tol, spread_tol, rc_eps,
           max_cand=50, max_pair=5, timeout=30, seed=0, spread_steps=SPREAD_STEPS,
           spread_lia=False, exclude=()):
    """Pick one candidate per query with RCs in tolerance, the mean in a box around mu and the spread in its window

    Args:
        a: private cluster id
        query_ids: indices of the private queries to assign
        rc_targets: target RC of each query, in query_ids order
        pool: candidate pool with vectors X, exact RCs rc and mirror partners
        c: public cluster the private cluster is mapped to
        mu: centre the queries' mean must stay near
        spread: target relative spread times the squared radius, or 0 to skip it
        mean_tol: per-coordinate tolerance on the mean
        spread_tol: relative tolerance on the spread
        rc_eps: relative tolerance on each query's RC
        max_cand: most single candidates offered per query
        max_pair: least number of mirror pairs offered per pair of queries
        timeout: Z3 time limit in seconds
        seed: seed for candidate sampling and for Z3
        spread_steps: number of integer units the spread tolerance is split into
        spread_lia: encode the spread window as integer arithmetic instead of pseudo-Boolean
        exclude: candidate ids already used elsewhere
    Returns:
        dict with status ("sat", "unsat" or "unknown"), timings, encoding sizes, and the chosen
        candidates {query: candidate} on sat or the unsat core and its queries on unsat
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    query_ids = [int(i) for i in query_ids]
    n, d = len(query_ids), len(mu)
    ids_c = np.setdiff1d(pool.ids(c), np.asarray(list(exclude), dtype=int))
    # comp[r, k] says candidate k has an RC close enough to query r's target
    comp = np.abs(pool.rc[ids_c][None, :] - np.asarray(rc_targets)[:, None]) \
        <= rc_eps * np.asarray(rc_targets)[:, None]

    # only offer singles close to mu and mirror pairs whose sum is close to 2*mu, so any
    # mix of them can land the mean in its box, a random set of n vectors almost never would
    single_dev = mean_tol * (n / 2 if n > 1 else 1)
    safe = np.abs(pool.X[ids_c] - mu).max(1) <= single_dev
    cand = {}
    for r, i in enumerate(query_ids):
        ids = ids_c[comp[r] & safe]
        if len(ids) > max_cand:
            ids = np.sort(rng.choice(ids, max_cand, replace=False))
        cand[i] = [int(j) for j in ids]
    loc = {int(j): r for r, j in enumerate(ids_c)}
    pj = [(int(j), int(pool.partner[j])) for j in ids_c if pool.partner[j] > j
          and int(pool.partner[j]) in loc
          and np.abs(pool.X[j] + pool.X[pool.partner[j]] - 2 * mu).max() <= 2 * mean_tol]
    # a mirror pair can serve two different queries if each half fits the RC of its query,
    # sample a few such pairs per ordered pair of queries to keep the encoding small
    pairs = {}
    per_pair = max(max_pair, PAIR_BUDGET // max(n * (n - 1), 1))
    if n > 1 and pj:
        J = np.array([loc[j] for j, _ in pj])
        J2 = np.array([loc[j2] for _, j2 in pj])
        for r, i in enumerate(query_ids):
            for r2, i2 in enumerate(query_ids):
                if i == i2:
                    continue
                ok = np.nonzero(comp[r, J] & comp[r2, J2])[0]
                if len(ok) > per_pair:
                    ok = rng.choice(ok, per_pair, replace=False)
                for t in ok:
                    pairs[i, i2, pj[t][0], pj[t][1]] = None

    # one Boolean per single (y) or mirror pair (u), each mapping the queries it covers to candidates,
    # g, mean and spread are assumption literals so the unsat core says what failed
    s = z3.Solver()
    s.set("timeout", int(timeout * 1000), "random_seed", seed)
    lits = []
    for i in query_ids:
        for j in cand[i]:
            lits.append((z3.Bool(f"y_{i}_{j}"), {i: j}))
    for (i, i2, j, j2) in pairs:
        lits.append((z3.Bool(f"u_{i}_{i2}_{j}_{j2}"), {i: j, i2: j2}))
    g = {i: z3.Bool(f"g_{i}") for i in query_ids}
    m_a, s_a = z3.Bool(f"mean_{a}"), z3.Bool(f"spread_{a}")

    cover, users, assign = {i: [] for i in query_ids}, {}, {}
    for v, amap in lits:
        for i, j in amap.items():
            cover[i].append(v)
            users.setdefault(j, []).append(v)
            assign.setdefault((i, j), []).append(v)
    for i in query_ids:                            # each query gets exactly one candidate
        s.add(z3.Implies(g[i], z3.PbEq([(v, 1) for v in cover[i]], 1) if cover[i] else z3.BoolVal(False)))
    for j, vs in users.items():                    # each candidate is used at most once
        if len(vs) > 1:
            s.add(z3.AtMost(*vs, 1))

    # mean box per coordinate, the pool vectors are integers so the sums are exact pseudo-Boolean terms
    Xsum = np.array([pool.X[list(amap.values())].sum(0) for _, amap in lits]).astype(np.int64)
    mean_cons = []
    for t in range(d):
        lo, hi = int(np.ceil(n * (mu[t] - mean_tol))), int(np.floor(n * (mu[t] + mean_tol)))
        terms = [(v, int(Xsum[r, t])) for r, (v, _) in enumerate(lits) if Xsum[r, t] != 0]
        mean_cons += [z3.PbGe(terms, lo) if terms else z3.BoolVal(lo <= 0),
                      z3.PbLe(terms, hi) if terms else z3.BoolVal(hi >= 0)]
    s.add(z3.Implies(m_a, z3.And(mean_cons)))

    if spread and n > 1:
        # squared distances to mu stand in for the spread, which is off by at most the mean error
        # d*mean_tol^2, weights are rounded to small integers and the window widened for rounding
        unit = spread * spread_tol / spread_steps
        w = np.array([((pool.X[list(amap.values())] - mu) ** 2).sum() for _, amap in lits])
        wi = np.round(w / unit).astype(np.int64)
        lo = int(np.floor(n * spread * (1 - spread_tol) / unit)) - n
        hi = int(np.ceil(n * (spread * (1 + spread_tol) + d * mean_tol ** 2) / unit)) + n
        terms = [(v, int(wi[r])) for r, (v, _) in enumerate(lits)]
        if spread_lia:
            tot = z3.Sum([z3.If(v, int(wv), 0) for v, wv in terms])
            s.add(z3.Implies(s_a, z3.And(tot >= lo, tot <= hi)))
        else:
            s.add(z3.Implies(s_a, z3.And(z3.PbGe(terms, lo), z3.PbLe(terms, hi))))
    else:
        s.add(s_a)

    t_build = time.time() - t0

    res = s.check(*([g[i] for i in query_ids] + [m_a, s_a]))
    out = {"status": str(res), "time": time.time() - t0, "t_build": t_build,
           "n_y": sum(1 for _, am in lits if len(am) == 1), "n_u": len(pairs),
           "n_cand_min": min(len(v) for v in cand.values())}
    if res == z3.sat:
        mdl = s.model()
        choice = {}
        for v, amap in lits:
            if z3.is_true(mdl.eval(v, model_completion=True)):
                choice.update(amap)
        out["choice"] = choice
        out["n_pairs_used"] = sum(1 for v, am in lits if len(am) == 2
                                  and z3.is_true(mdl.eval(v, model_completion=True)))
    elif res == z3.unsat:
        # the core names the queries with no usable candidate and whether the mean or spread failed
        core = [str(l) for l in s.unsat_core()]
        out["core"] = core
        out["core_queries"] = [i for i in query_ids if str(g[i]) in core]
    return out


# exact spread encoding
def cand_cap(n, max_cand, term_budget):
    """Candidates per query, capped so a group of n queries has about term_budget pair terms"""
    return int(min(max_cand, max(5, np.sqrt(term_budget / max(n * (n - 1) // 2, 1)))))


def select_exact(a, query_ids, rc_targets, pool, c, spread, spread_tol, rc_eps, max_cand=50, timeout=30,
                 seed=0, exclude=(), fixed=None, term_budget=40_000):
    """Pick one candidate per query so each RC is within tolerance and the exact spread is in its window

    Args:
        a: private cluster id
        query_ids: indices of the private queries to assign
        rc_targets: target RC of each query, in query_ids order
        pool: candidate pool with vectors X and exact RCs rc
        c: public cluster the private cluster is mapped to
        spread: target relative spread times the squared radius, or 0 to skip it
        spread_tol: relative tolerance on the spread
        rc_eps: relative tolerance on each query's RC
        max_cand: most candidates offered per query
        timeout: solver time limit in seconds
        seed: seed for candidate sampling and for the solver
        exclude: candidate ids already used elsewhere
        fixed: (m x d) points already chosen for the same cluster, included in the spread
        term_budget: rough number of pair terms the encoding may have
    Returns:
        dict with status ("sat", "unsat" or "unknown"), timings, encoding sizes, and the chosen
        candidates {query: candidate} on sat or the unsat core and its queries on unsat
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    query_ids = [int(i) for i in query_ids]
    rc_targets = np.asarray(rc_targets, dtype=float)
    n = len(query_ids)
    F = np.zeros((0, pool.X.shape[1])) if fixed is None else np.asarray(fixed, dtype=float)
    N = n + len(F)
    ids_c = np.setdiff1d(pool.ids(c), np.asarray(list(exclude), dtype=int))
    # each query is offered a random sample of the RC-compatible candidates, sized so the
    # quadratic number of pair terms stays near term_budget
    err = np.abs(pool.rc[ids_c][None, :] - rc_targets[:, None]) / rc_targets[:, None]
    n_pairs = n * (n - 1) // 2
    K = cand_cap(n, max_cand, term_budget)
    cand = {}
    for r, i in enumerate(query_ids):
        ids = ids_c[err[r] <= rc_eps]
        if len(ids) > K:
            ids = rng.choice(ids, K, replace=False)
        cand[i] = [int(j) for j in np.sort(ids)]

    # QF_FD handles the large pseudo-boolean sums much faster than the default solver
    s = z3.SolverFor("QF_FD")
    s.set("timeout", int(timeout * 1000))
    s.set("random_seed", seed)
    y = {(i, j): z3.Bool(f"y_{i}_{j}") for i in query_ids for j in cand[i]}
    g = {i: z3.Bool(f"g_{i}") for i in query_ids}
    s_a = z3.Bool(f"spread_{a}")
    users = {}
    for (i, j), v in y.items():
        users.setdefault(j, []).append(v)
    for i in query_ids:                            # each query gets exactly one candidate
        one = z3.PbEq([(y[i, j], 1) for j in cand[i]], 1) if cand[i] else z3.BoolVal(False)
        s.add(z3.Implies(g[i], one))
    for vs in users.values():                      # each candidate is used at most once
        if len(vs) > 1:
            s.add(z3.AtMost(*vs, 1))

    spread_terms = None
    if spread and N > 1:
        # N^2 times the spread equals the sum of squared distances over all pairs of points, so it
        # splits into pair terms between new queries, linear terms against fixed points and a constant
        T = N * N * spread
        const = 0.0
        if len(F) > 1:
            const = float(sq_pairwise(F, F).sum() / 2)
        raw = []                                   # spread terms over candidate pairs
        for i in query_ids:
            if len(F) and cand[i]:
                w_lin = sq_pairwise(pool.X[cand[i]], F).sum(1)
                raw += [(y[i, j], float(w)) for j, w in zip(cand[i], w_lin)]
        for r, i in enumerate(query_ids):
            for i2 in query_ids[r + 1:]:
                if not cand[i] or not cand[i2]:
                    continue
                W = sq_pairwise(pool.X[cand[i]], pool.X[cand[i2]])
                for p, j in enumerate(cand[i]):
                    for q, j2 in enumerate(cand[i2]):
                        if j != j2:
                            raw.append((z3.And(y[i, j], y[i2, j2]), float(W[p, q])))
        # round weights to integer units and widen the window by half a unit per term, so rounding
        # never cuts off a real solution
        unit = T * spread_tol / (50.0 * max(n_pairs + n, 1))
        spread_terms = [(e, int(round(w / unit))) for e, w in raw if round(w / unit) != 0]
        slack = (n_pairs + n) * 0.5

        def window(tol):
            lo = int(np.floor((T * (1 - tol) - const) / unit - slack))
            hi = int(np.ceil((T * (1 + tol) - const) / unit + slack))
            return z3.And(z3.PbGe(spread_terms, lo), z3.PbLe(spread_terms, hi)) if spread_terms \
                else z3.BoolVal(lo <= 0 <= hi)
        s.add(z3.Implies(s_a, window(spread_tol)))
    else:
        s.add(s_a)

    t_build = time.time() - t0

    res = s.check(*([g[i] for i in query_ids] + [s_a]))
    out = {"status": str(res), "time": time.time() - t0, "t_build": t_build,
           "n_y": len(y), "n_u": 0, "n_terms": 0 if spread_terms is None else len(spread_terms),
           "n_cand_min": min(len(v) for v in cand.values()) if cand else 0, "n_pairs_used": 0}
    model = None
    if res == z3.sat:
        model = s.model()
    if model is not None:
        # a model that leaves a query unassigned is not a usable answer
        choice = {i: j for (i, j), v in y.items() if z3.is_true(model.eval(v, model_completion=True))}
        if len(choice) == n:
            out["choice"] = choice
        else:
            out["status"] = "unknown"
    elif res == z3.unsat:
        # the core names the queries whose RCs cannot be met and whether the spread failed
        core = [str(l) for l in s.unsat_core()]
        out["core"] = core
        out["core_queries"] = [i for i in query_ids if str(g[i]) in core]
    return out


def spread_units(query_ids, cand, pool, F, spread, spread_tol):
    """Build the integer spread window of select_exact, also used by fill.py

    Args:
        query_ids: indices of the private queries to assign
        cand: candidate ids offered to each query
        pool: candidate pool with vectors X
        F: points already chosen for the same cluster
        spread: target relative spread times the squared radius
        spread_tol: relative tolerance on the spread
    Returns:
        (lin, pair, lo, hi): linear weights {(i, j): w}, pair weights {((i, j), (i2, j2)): w} and
        the window bounds, all in integer units
    """
    n, N = len(query_ids), len(query_ids) + len(F)
    n_pairs = n * (n - 1) // 2
    T = N * N * spread
    const = float(sq_pairwise(F, F).sum() / 2) if len(F) > 1 else 0.0
    unit = T * spread_tol / (50.0 * max(n_pairs + n, 1))
    lin, pair = {}, {}
    # terms against the fixed points
    for i in query_ids:
        if len(F) and cand[i]:
            for j, w in zip(cand[i], sq_pairwise(pool.X[cand[i]], F).sum(1)):
                if round(w / unit):
                    lin[i, j] = int(round(w / unit))
    # terms between two new queries
    for r, i in enumerate(query_ids):
        for i2 in query_ids[r + 1:]:
            if not cand[i] or not cand[i2]:
                continue
            W = sq_pairwise(pool.X[cand[i]], pool.X[cand[i2]])
            for p, j in enumerate(cand[i]):
                for q, j2 in enumerate(cand[i2]):
                    if j != j2 and round(W[p, q] / unit):
                        pair[(i, j), (i2, j2)] = int(round(W[p, q] / unit))
    # widen by half a unit per term to cover rounding
    slack = (n_pairs + n) * 0.5
    lo = int(np.floor((T * (1 - spread_tol) - const) / unit - slack))
    hi = int(np.ceil((T * (1 + spread_tol) - const) / unit + slack))
    return lin, pair, lo, hi


def sq_pairwise(A, B):
    """Squared distances between rows of A and rows of B, as a |A| x |B| float64 array"""
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T, 0.0)
