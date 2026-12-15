"""Main loop of the generator. Z3 maps private clusters onto public clusters (mapping.py), then for
each mapped pair Z3 picks one pool candidate per query (selector.py), and the unsat cores decide which
new candidates gradient descent adds. Pairs that keep failing are blocked and the cluster is remapped,
and if no full workload is found the stuck clusters get a best-effort MaxSMT fill (fill.py)

Run:  python workload.py [--stats siftsmall_stats.json] [--data DIR] [--name siftsmall]
"""
import argparse
import collections
import json
import os
import time

import numpy as np

from check import check_cluster
from fill import apply_fill, fill_stuck
from mapping import best_partial, solve_pi
from pool import Pool, in_cell, sq_dists
from selector import select, select_exact
from stats import DEFAULT_DIR, base_radius, kmeans, load, nearest_cluster


class Facts:
    """Facts learned during the run, such as blocked pairs, kept as a list of dicts and saved as JSON"""
    def __init__(self, path):
        """Load existing facts from path if it exists, path may be empty to keep them in memory"""
        self.path, self.items = path, []
        if path and os.path.exists(path):
            with open(path) as f:
                self.items = json.load(f)

    def add(self, type_, args, proven, **extra):
        """Record a fact of type type_ about args, proven says whether it holds in general or only for this pool"""
        self.items.append({"type": type_, "args": list(args), "proven": proven, **extra})

    def of(self, type_):
        """All facts of the given type"""
        return [f for f in self.items if f["type"] == type_]

    def save(self):
        """Write the facts to the JSON file"""
        if self.path:
            with open(self.path, "w") as f:
                json.dump(self.items, f, indent=1)


class timed:
    """Context manager that adds the wall time of a block to ctx["t"][key], for the run's time breakdown"""
    def __init__(self, ctx, key):
        self.ctx, self.key = ctx, key

    def __enter__(self):
        self.t0 = time.time()

    def __exit__(self, *exc):
        self.ctx["t"][self.key] += time.time() - self.t0


def split_groups(ids, rcs, max_group):
    """Split a cluster's queries into groups by sorting on RC and dealing round-robin

    Dealing round-robin gives every group a similar mix of easy and hard RCs

    Args:
        ids: private query indices of the cluster
        rcs: RC of each query in ids
        max_group: largest allowed group size
    Returns:
        list of sorted index arrays, one per group
    """
    g = int(np.ceil(len(ids) / max_group))
    order = np.argsort(rcs)
    return [np.sort(np.asarray(ids)[order[k::g]]) for k in range(g)]


def solve_pair(a, c, ctx, log):
    """Place private cluster a in public cluster c (step 2), in box mode or by handing off to exact mode

    Args:
        a: private cluster id
        c: public cluster id
        ctx: shared run state (arguments, pool, statistics, caches)
        log: function that prints a line
    Returns:
        True if every query got a candidate and the cluster passed the check, the result goes to ctx["cache"]
    """
    P, pool, a_ids = ctx["P"], ctx["pool"], ctx["groups"][a]
    if P.select == "exact":
        return solve_pair_exact(a, c, ctx, log)
    mu, spread = ctx["target"](a, c)
    # big clusters make the selection too large for Z3, so solve them in groups
    groups = split_groups(a_ids, ctx["rc"][a_ids], P.max_group) if len(a_ids) > P.max_group else [a_ids]
    if len(groups) > 1:
        log(f"    {a} -> {c}: {len(a_ids)} queries split into groups of {[len(g) for g in groups]}")
    # hardest group first, the last group gets the remaining spread
    groups.sort(key=lambda g: -ctx["rc"][g].max())
    choice, used, n, done = {}, set(), len(a_ids), 0.0
    for gi, g_ids in enumerate(groups):
        tag = f"{a} -> {c}" + (f" group {gi}" if len(groups) > 1 else "")
        last = gi == len(groups) - 1
        # a lone group uses the cluster's window, earlier groups a looser one, and the last group
        # aims at whatever spread is left so the cluster total comes out right
        if len(groups) == 1:
            sp_g, tol_g = spread, P.spread_tol
        elif not last:
            sp_g, tol_g = spread, P.group_spread_tol
        else:
            sp_g = (n * spread - done) / len(g_ids)
            tol_g = 0.8 * P.spread_tol * n * spread / (len(g_ids) * sp_g) if sp_g > 0 else 0
            if sp_g <= 0:
                log(f"    {tag}: no spread left for the last group")
                return False
            log(f"    {tag}: spread target {sp_g:.0f} +-{tol_g:.1%} (remainder of cluster total)")
        got = solve_group(a, c, g_ids, mu, sp_g, tol_g, used, tag, ctx, log)
        if got is None:
            return False
        choice.update(got)
        used.update(got.values())
        # add up the spread of the solved groups so the last group knows what is left
        Qg = pool.X[[got[i] for i in g_ids]]
        done += len(g_ids) * float(((Qg - Qg.mean(0)) ** 2).sum(1).mean())
    Qa = pool.X[[choice[i] for i in a_ids]]
    if len(groups) > 1:                            # groups were checked alone, so check the whole cluster
        with timed(ctx, "check"):
            fails, info = check_cluster(Qa, c, ctx["rc"][a_ids], mu, spread, pool.C, pool.D, pool.k,
                                        pool.margin, P.spread_tol, P.rc_eps)
        log(f"    {a} -> {c} combined: {'ok' if not fails else 'FAIL ' + ','.join(fails)} "
            + " ".join(f"{k} {v:.4g}" for k, v in info.items()))
        if fails:
            return False
    ctx["cache"][a, c] = Qa
    return True


def descend_for(which, g_ids, c, mu, spread, used, ctx, min_pairs=10):
    """Run gradient descent for each query in `which` that has too few usable candidates

    Args:
        which: private query indices to check
        g_ids: all query indices of the group, used as RC targets for the mirror
        c: public cluster id
        mu: centre of the cluster in c
        spread: absolute spread target, or None
        used: candidate ids already taken by other groups
        ctx: shared run state
        min_pairs: fewest usable candidates a query should have
    """
    P, pool = ctx["P"], ctx["pool"]
    exact = P.select == "exact"
    for i in which:
        # usable means RC-compatible and unused, and in box mode also a whole mirror pair whose
        # midpoint is inside the centre box
        ok = [j for j in pool.compatible(c, ctx["rc"][i], P.rc_eps)
              if j not in used and (exact or (pool.partner[j] >= 0 and pool.partner[j] not in used
              and np.abs(pool.X[j] + pool.X[pool.partner[j]] - 2 * mu).max() <= 2 * P.centre_tol))]
        if len(ok) < min_pairs:
            # aim the mirror at another query's RC so one pair can serve two queries
            others = ctx["rc"][[i2 for i2 in g_ids if i2 != i]]
            n0 = len(pool.X)
            pool.descend(c, ctx["rc"][i], mu, partner_targets=others, spread=spread, eps=P.rc_eps,
                         mirror=not exact)
            ctx["stats"]["descend_calls"] += 1
            ctx["stats"]["descend_added"] += len(pool.X) - n0


def subset_spread(spread, k, n):
    """Expected spread of k of a cluster's n points about their own mean

    Args:
        spread: spread of the whole cluster
        k: number of points in the subset
        n: number of points in the cluster
    Returns:
        spread scaled by (k-1)/k * n/(n-1)
    """
    return spread * (k - 1) / k * n / (n - 1)


def solve_pair_exact(a, c, ctx, log):
    """Place private cluster a in public cluster c with the exact spread encoding, group by group

    Args:
        a: private cluster id
        c: public cluster id
        ctx: shared run state
        log: function that prints a line
    Returns:
        True if every group was solved, the cluster's queries go to ctx["cache"]
    """
    P, pool, a_ids = ctx["P"], ctx["pool"], ctx["groups"][a]
    mu, spread = ctx["target"](a, c)
    # the number of spread terms grows with the square of the group size, so build big clusters in
    # small groups, hardest first
    groups = split_groups(a_ids, ctx["rc"][a_ids], P.exact_group) if len(a_ids) > P.exact_group else [a_ids]
    groups.sort(key=lambda g: -ctx["rc"][g].max())
    if len(groups) > 1:
        log(f"    {a} -> {c}: {len(a_ids)} queries built in groups of {[len(g) for g in groups]}")
    chosen, choice, used = [], {}, set()
    for gi, g_ids in enumerate(groups):
        tag = f"{a} -> {c}" + (f" group {gi}" if len(groups) > 1 else "")
        last = gi == len(groups) - 1
        # the window narrows as the cluster fills up, so early groups cannot drift to the edge of a
        # loose window that a small last group cannot pull back
        k = len(chosen) + len(g_ids)
        tol = P.spread_tol + (P.exact_group_tol - P.spread_tol) * (1 - k / len(a_ids))
        # earlier groups aim at the expected spread of that many points, the last at the cluster's own
        sp_k = spread if (last or not spread) else subset_spread(spread, len(chosen) + len(g_ids), len(a_ids))
        # points from earlier groups are fixed, so the window covers every point chosen so far
        fixed =(np.array(chosen, dtype=int), pool.X[[choice[i] for i in chosen]]) if chosen else None
        got = solve_group(a, c, g_ids, mu, sp_k, tol, used, tag, ctx, log, fixed=fixed)
        if got is None:
            return False
        choice.update(got)
        used.update(got.values())
        chosen += [int(i) for i in g_ids]
    ctx["cache"][a, c] = pool.X[[choice[i] for i in a_ids]]
    return True


def solve_group(a, c, g_ids, mu, spread, spread_tol, used, tag, ctx, log, fixed=None):
    """Pick a candidate for each query of one group, growing the pool from unsat cores until it works

    Args:
        a: private cluster id
        c: public cluster id
        g_ids: private query indices of the group
        mu: centre of the cluster in c
        spread: absolute spread target for the group, or None
        spread_tol: relative tolerance on the spread
        used: candidate ids already taken by other groups of the cluster
        tag: label for log lines
        ctx: shared run state
        log: function that prints a line
        fixed: (query ids, points) chosen earlier for the same cluster in exact mode, or None
    Returns:
        dict from query index to candidate id, or None if the group could not be solved
    """
    P, pool = ctx["P"], ctx["pool"]
    rcs = ctx["rc"][g_ids]
    spent = ctx["spent"]
    for attempt in range(P.attempts):
        # a pair that has eaten its sampling budget is unlikely to work, so give up on it
        if spent[a, c] >= P.pair_budget:
            log(f"    {tag}: sampling budget for {a} -> {c} used up ({spent[a, c]} candidates), giving up")
            return None
        # Z3 selects within a slightly tighter spread window so its answers pass the exact check,
        # and a new seed each attempt gives it a different subset of candidates
        if P.select == "exact":
            r = select_exact(a, g_ids, rcs, pool, c, spread, spread_tol * P.spread_slack, P.rc_eps,
                             max_cand=P.max_cand, timeout=P.timeout, seed=attempt,
                             exclude=used, fixed=None if fixed is None else fixed[1],
                             term_budget=P.term_budget)
        else:
            box = P.centre_tol if spread else 1e9
            r = select(a, g_ids, rcs, pool, c, mu, spread, box, spread_tol * P.spread_slack, P.rc_eps,
                       max_cand=P.max_cand, max_pair=P.max_pair,
                       timeout=P.timeout * max(1.0, len(g_ids) / 10),
                       seed=attempt, exclude=used)
        ctx["stats"]["select_calls"] += 1
        ctx["stats"]["select_time"] += r["time"]
        ctx["t"]["encode"] += r["t_build"]
        ctx["t"]["z3_select"] += r["time"] - r["t_build"]
        msg = (f"    {tag} try {attempt}: {r['status']} {r['time']:.1f}s "
               f"(singles {r['n_y']}, pairs {r['n_u']}, min cand/query {r['n_cand_min']})")
        if r["status"] == "sat":
            if P.select == "exact":
                # sat answers are correct by construction, RC and cell are exact in the pool
                log(msg + f" [{r['n_terms']} spread terms]")
                return r["choice"]
            # box mode only bounds the spread through the centre box, so check the answer exactly
            Qg = pool.X[[r["choice"][i] for i in g_ids]]
            with timed(ctx, "check"):
                fails, info = check_cluster(Qg, c, rcs, mu, spread, pool.C, pool.D, pool.k, pool.margin,
                                            spread_tol, P.rc_eps)
            log(msg + f" [{r['n_pairs_used']} mirror pairs used] check: {'ok' if not fails else 'FAIL ' + ','.join(fails)} "
                      + " ".join(f"{k} {v:.4g}" for k, v in info.items()))
            if not fails:
                return r["choice"]
            continue
        if r["status"] == "unsat":
            core = r["core"]
            # target the queries the core names, or the whole group if it names none
            which = r["core_queries"] or list(g_ids)
            # a mean or spread in the core means the candidates work alone but not together
            stat_in_core = any(x.startswith(("mean", "spread")) for x in core)
            before = len(pool.X)
            if P.select == "exact":
                # descend towards the RCs named in the core, starting on the spread shell when the
                # spread is in the core
                with timed(ctx, "descend"):
                    pool.descend_targets(c, ctx["rc"][which], mu, spread=spread or None,
                                         eps=P.rc_eps, chains=P.chains, shell=stat_in_core)
                ctx["stats"]["descend_calls"] += 1
                ctx["stats"]["descend_added"] += len(pool.X) - before
            else:
                # sample mirror pairs aimed at the core's RCs, more of them when the spread is in
                # the core, then descend for queries that still have few
                with timed(ctx, "sample"):
                    pool.sample_targeted(c, ctx["rc"][which], P.rc_eps, need=P.max_cand, center=mu,
                                         spread=spread or None, near=P.centre_tol,
                                         batch=P.batch, min_batches=2 if stat_in_core else 1)
                with timed(ctx, "descend"):
                    descend_for(which, g_ids, c, mu, spread, used, ctx)
            added = len(pool.X) - before
            spent[a, c] += added
            ctx["last_core"][a] = core
            log(msg + f" core {core if len(core) <= 6 else core[:6] + ['...']} -> +{added} candidates in cell {c}")
            if added == 0:                         # nothing new to try, so retrying would repeat the same unsat
                break
            continue
        # timeout gives no core, so grow the pool for the whole group and retry
        before = len(pool.X)
        if P.select == "exact":
            with timed(ctx, "descend"):
                pool.descend_targets(c, rcs, mu, spread=spread or None, eps=P.rc_eps,
                                     chains=P.chains, shell=True)
            ctx["stats"]["descend_calls"] += 1
            ctx["stats"]["descend_added"] += len(pool.X) - before
            spent[a, c] += len(pool.X) - before
            log(msg + f" (timeout: +{len(pool.X) - before} candidates by descent, retry)")
            continue
        with timed(ctx, "sample"):
            pool.sample_targeted(c, rcs, P.rc_eps, need=P.max_cand, center=mu, spread=spread or None,
                                 near=P.centre_tol, batch=P.batch, min_batches=1)
        with timed(ctx, "descend"):
            descend_for(g_ids, g_ids, c, mu, spread, used, ctx)
        spent[a, c] += len(pool.X) - before
        log(msg + f" (timeout: +{len(pool.X) - before} candidates, retry with a new random subset)")
    return None


def free_pairing(ctx, tag, log):
    """Delete the candidates sampled for a failed pairing so they don't bloat the pool

    Args:
        ctx: shared run state
        tag: pool tag of the pairing, a * M + c
        log: function that prints a line
    """
    pool = ctx["pool"]
    before = len(pool.X)
    pool.drop(tag)
    log(f"    freed {before - len(pool.X)} candidates of the failed pairing (pool {len(pool.X)})")


def save_cache(ctx):
    """Save the solved pairs and their centres to --cache so --resume can skip them

    Args:
        ctx: shared run state
    """
    path = ctx["P"].cache
    if not path:
        return
    arrs = {}
    for (a, c), Qa in ctx["cache"].items():
        arrs[f"Q_{a}_{c}"] = Qa
        arrs[f"centre_{a}_{c}"] = ctx["centres"][a, c]
    # write to a temp file and rename, so a killed run never leaves a broken cache
    np.savez(path + ".tmp.npz", **arrs)
    os.replace(path + ".tmp.npz", path)


def load_cache(ctx):
    """Load solved pairs and their centres from --cache into ctx, if the file exists

    Args:
        ctx: shared run state
    """
    path = ctx["P"].cache
    if not (path and os.path.exists(path)):
        return
    z = np.load(path)
    for key in z.files:
        if key.startswith("Q_"):
            a, c = map(int, key[2:].split("_"))
            ctx["cache"][a, c] = z[key]
            ctx["centres"][a, c] = z[f"centre_{a}_{c}"]


def generate(ctx, log):
    """Alternate mapping (step 1) and selection (step 2) until every private cluster is placed

    Args:
        ctx: shared run state
        log: function that prints a line
    Returns:
        dict with status "sat" (workload Q and map pi), "unsat" (proof) or "unknown" (partial map,
        stuck clusters and their last cores), plus the number of rounds
    """
    P, pool, facts = ctx["P"], ctx["pool"], ctx["facts"]
    priv, M = ctx["priv"], len(pool.C)

    def step1():
        """Map private to public clusters with Z3, or None if no map is left"""
        # solved pairs cost 0 so the map keeps them
        base = ctx["pair_cost"]
        cost = {a: [0 if (a, c) in ctx["cache"] else base[a][c] for c in range(M)] for a in priv}
        with timed(ctx, "z3_step1"):
            return solve_pi(priv, M, facts, cost, keep=list(ctx["cache"]),
                            size={a: len(ctx["groups"][a]) for a in priv})

    def stuck_report(rnd):
        """Result for a run that ended without a full workload, with the best partial map of solved pairs"""
        part = best_partial(priv, M, list(ctx["cache"]), {a: len(ctx["groups"][a]) for a in priv})
        stuck = [a for a in priv if a not in part]
        return {"status": "unknown", "rounds": rnd, "partial": part, "stuck": stuck,
                "stuck_cores": {int(a): ctx["last_core"].get(a) for a in stuck}}

    for rnd in range(1, P.max_rounds + 1):
        pi = step1()
        if pi is None and any(not f["proven"] for f in facts.of("pair_blocked")):
            # unsat only because of blocks, which depend on the pool, so not a proof
            log(f"round {rnd}: step 1 UNSAT with the blocks so far -> unknown")
            return stuck_report(rnd)
        if pi is None:                             # no blocks involved, so no map exists at all
            return {"status": "unsat", "proof": True, "rounds": rnd}
        new = [a for a in priv if (a, pi[a]) not in ctx["cache"]]
        log(f"round {rnd}: pi = {pi}  (new pairs for {new})")
        # step 2, assign candidates to the queries of each newly mapped pair
        failed = []
        for a in new:
            c = pi[a]
            # tag new candidates with the pair so they can be dropped if it fails
            pool.tag = a * M + c
            ok = solve_pair(a, c, ctx, log)
            pool.tag = -1
            if ok:
                save_cache(ctx)
            if not ok:                             # block the failed pair for the rest of the run
                failed.append(a)
                with timed(ctx, "other"):
                    free_pairing(ctx, a * M + c, log)
                ctx["centres"].pop((a, c), None)
                ctx["fail_count"][a, c] = ctx["fail_count"].get((a, c), 0) + 1
                facts.add("pair_blocked", [a, c], False, pool_size=int(len(pool.ids(c))))
        facts.save()
        log(f"round {rnd}: solved pairs so far {sorted(ctx['cache'])}; pool {len(pool.X)}")
        log(f"round {rnd}: time so far " + json.dumps({k: round(v, 1) for k, v in ctx["t"].items()}))
        # every mapped pair is solved, so put the clusters' queries together into the workload
        if not failed:
            Q = np.zeros((len(ctx["labels"]), pool.D.shape[1]))
            for a in priv:
                Q[ctx["groups"][a]] = ctx["cache"][a, pi[a]]
            return {"status": "sat", "Q": Q, "pi": pi, "rounds": rnd}
    return stuck_report(P.max_rounds)


def main():
    """Parse arguments, build the pool, run the generator, check the result and write the outputs"""
    ap =argparse.ArgumentParser()
    ap.add_argument("--stats", default="siftsmall_stats.json")
    ap.add_argument("--data", default=DEFAULT_DIR)
    ap.add_argument("--name", default="siftsmall")
    ap.add_argument("--select", choices=("exact", "box"), default="exact",
                    help="exact: spread encoded exactly from pairwise distances, no centre box (default); "
                         "box: mean kept within --centre-tol of the generator centre, mirror pairs")
    ap.add_argument("--exact-group-tol", type=float, default=0.15,
                    help="exact mode: spread tolerance of the intermediate groups (cumulative)")
    ap.add_argument("--exact-group", type=int, default=4,
                    help="exact mode: build clusters with more queries in groups of at most this many")
    ap.add_argument("--term-budget", type=int, default=20_000,
                    help="exact mode: about this many pair terms in the spread sum (caps candidates/query)")
    ap.add_argument("--fill-timeout", type=float, default=30,
                    help="seconds per MaxSMT best-effort fill of a stuck cluster (group)")
    ap.add_argument("--centre-tol", type=float, default=1.0,
                    help="selected queries' mean stays within this of the generator's centre per "
                         "coordinate (internal: keeps the spread linear for Z3; not a statistic)")
    ap.add_argument("--spread-tol", type=float, default=0.05, help="relative tolerance on cluster spread")
    ap.add_argument("--spread-slack", type=float, default=0.9,
                    help="Z3 selects within this fraction of the spread tolerance (rounding headroom "
                         "for the exact check, which uses the full tolerance)")
    ap.add_argument("--rc-eps", type=float, default=0.05, help="relative tolerance on per-query RC")
    ap.add_argument("--margin-rel", type=float, default=1e-5)
    ap.add_argument("--pool", type=int, default=1000, help="initial antithetic pairs per cell")
    ap.add_argument("--batch", type=int, default=500, help="pairs per targeted resampling batch")
    ap.add_argument("--chains", type=int, default=8, help="gradient-descent chains per RC named in an UNSAT core (exact mode)")
    ap.add_argument("--max-cand", type=int, default=50, help="candidates per query given to Z3")
    ap.add_argument("--max-pair", type=int, default=5, help="mirror pairs per ordered query pair given to Z3")
    ap.add_argument("--timeout", type=float, default=20, help="seconds per Z3 selection (scaled by n/10 for clusters of n > 10 queries)")
    ap.add_argument("--max-group", type=int, default=20, help="split clusters with more queries into groups")
    ap.add_argument("--group-spread-tol", type=float, default=0.08,
                    help="spread tolerance for all but the last group of a split cluster")
    ap.add_argument("--attempts", type=int, default=6, help="select/resample attempts per pairing")
    ap.add_argument("--max-rounds", type=int, default=20)
    ap.add_argument("--pair-budget", type=int, default=150_000,
                    help="max candidates sampled for one (private, public) pairing over the whole run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facts", default="facts.json")
    ap.add_argument("--pool-out", default="pool.npz")
    ap.add_argument("--cache", default="cache.npz", help="solved pairs (queries and centres), saved as they are solved")
    ap.add_argument("--resume", action="store_true", help="reuse facts.json, pool.npz and the solved pairs in --cache")
    ap.add_argument("--out", default="workload_queries.npy")
    P = ap.parse_args()
    if P.select == "exact" and P.spread_slack > 0.95:
        ap.error("--spread-slack must be <= 0.95 so that every Z3 answer meets --spread-tol exactly")
    log = lambda s: print(s, flush=True)

    # load the private statistics and cluster the public dataset
    with open(P.stats) as f:
        st = json.load(f)
    labels = np.array(st["per_query"]["cluster"])
    pc = {e["cluster"]: e for e in st["per_cluster"]}
    rc = np.array(st["per_query"]["rc"])
    D, _ = load(P.data, P.name)
    C = kmeans(D, st["M"])
    margin = P.margin_rel * float(np.median(sq_dists(D, C).min(1)))

    # initial candidate pool for every public cluster
    t0 = time.time()
    pool = Pool(D, C, st["k"], margin, seed=P.seed)
    if P.resume and os.path.exists(P.pool_out):
        pool.load(P.pool_out)
    else:
        # facts learned on an old pool don't apply to a fresh one
        if os.path.exists(P.facts) and not P.resume:
            os.remove(P.facts)
        for c in range(len(C)):
            pool.sample(c, P.pool)
        if P.pool_out:
            pool.save(P.pool_out)
    t_pool = time.time() - t0
    log(f"public {P.name}: base {D.shape}, M {len(C)}, margin {margin:.3f}; "
        f"pool {len(pool.X)} candidates in {t_pool:.1f}s "
        f"(per cell {np.bincount(pool.cell, minlength=len(C)).tolist()})")

    priv = sorted(set(labels.tolist()))
    ctx = {"P": P, "pool": pool, "facts": Facts(P.facts), "labels": labels, "pc": pc, "rc": rc,
           "priv": priv, "groups": {a: np.nonzero(labels == a)[0] for a in priv}, "cache": {},
           "stats": {"select_calls": 0, "select_time": 0.0, "descend_calls": 0, "descend_added": 0},
           "last_core": {}, "fail_count": {},
           "spent": collections.Counter(), "t": collections.Counter({"pool": t_pool})}
    r_pub = base_radius(D, C)
    pub_lab = nearest_cluster(D, C)
    ctx["centres"] = {}
    if P.resume:
        load_cache(ctx)
        log(f"resumed {len(ctx['cache'])} solved pairs from {P.cache}")
    elif P.cache and os.path.exists(P.cache):       # a fresh run starts with no solved pairs
        os.remove(P.cache)

    def centre(a, c):
        """Pick the point where sampling and descent start for private cluster a in public cluster c

        Args:
            a: private cluster id
            c: public cluster id
        Returns:
            rounded vector inside c and the data box, cached in ctx["centres"]
        """
        if (a, c) not in ctx["centres"]:
            # seeding on the fail count gives a new direction after each failure of the pairing
            rng = np.random.default_rng([P.seed, a, c, ctx["fail_count"].get((a, c), 0)])
            ids = np.nonzero(pub_lab == c)[0]
            # move centre_ratio radii from the centroid towards a random base vector, shrinking the
            # step when no direction lands inside the cell and the data box
            rho, v = (pc[a]["centre_ratio"] or 0.0) * r_pub[c], None
            for _ in range(6):
                for x in rng.choice(ids, min(64, len(ids)), replace=False):
                    u = D[x] - C[c]
                    if np.linalg.norm(u) == 0:
                        continue
                    # round so mirror pairs average to it exactly
                    w = np.round(C[c] + rho * u / np.linalg.norm(u))
                    if (w >= pool.lo).all() and (w <= pool.hi).all() and in_cell(w[None], C, c, margin)[0]:
                        v = w
                        break
                if v is not None:
                    break
                rho *= 0.7
            ctx["centres"][a, c] = v if v is not None else np.round(C[c])
        return ctx["centres"][a, c]

    def target(a, c):
        """Centre and absolute spread target for a in c, the spread is None if a has no relative spread"""
        rs =pc[a]["rel_spread"]
        return centre(a, c), (rs * r_pub[c] ** 2 if rs is not None else None)
    ctx["target"] = target
    # mapping cost, percent of a's queries with fewer than 5 RC-compatible candidates in c
    ctx["pair_cost"] = {a: [int(round(100 * np.mean([len(pool.compatible(c, r, P.rc_eps)) < 5
                                                     for r in rc[ctx["groups"][a]]])))
                            for c in range(len(C))] for a in priv}
    log("step 1 cost (share of rare RCs): " + str(ctx["pair_cost"]))
    ctx["t"]["setup"] += time.time() - t0 - t_pool
    res = generate(ctx, log)
    dt = time.time() - t0
    if P.pool_out:
        pool.save(P.pool_out)

    facts = ctx["facts"].items
    summary = {"status": res["status"], "rounds": res["rounds"], "time": dt, "t_pool": t_pool,
               "pool_size": int(len(pool.X)), **ctx["stats"],
               "time_breakdown": {**{k: round(v, 1) for k, v in ctx["t"].items()},
                                  "unaccounted": round(dt - sum(ctx["t"].values()), 1)},
               "facts": {t: sum(f["type"] == t for f in facts) for t in ("pair_blocked",)},
               "proven_pair_blocks": sum(f["type"] == "pair_blocked" and f["proven"] for f in facts),
               "fail_count": {f"{a}->{c}": n for (a, c), n in sorted(ctx["fail_count"].items())}}
    if res["status"] == "sat":
        np.save(P.out, res["Q"])
        summary["pi"] = {int(a): int(c) for a, c in res["pi"].items()}
        # final check of the whole workload
        Q, worst = res["Q"], {}
        for a in priv:
            idx = ctx["groups"][a]
            mu_t, sp_t = target(a, res["pi"][a])
            fails, info = check_cluster(Q[idx], res["pi"][a], rc[idx], mu_t, sp_t, C, D, st["k"], margin,
                                        P.spread_tol, P.rc_eps)
            assert not fails, (a, fails)
            # keep the worst value of each check statistic over all clusters
            for k_, v in info.items():
                worst[k_] = min(worst.get(k_, v), v) if k_ == "min_gap" else max(worst.get(k_, v), v)
        summary["final_check"] = {"ok": True, **worst}
        summary["centre_ratio"] = {int(a): {"private": pc[a]["centre_ratio"], "generated": float(
            np.linalg.norm(Q[ctx["groups"][a]].mean(0) - C[res["pi"][a]]) / r_pub[res["pi"][a]])} for a in priv}
        log(f"wrote {P.out}")
    else:
        summary["proof"] = res.get("proof")
        if "stuck" in res:
            part = res["partial"]
            summary["partial_pi"] = {int(a): int(c) for a, c in part.items()}
            summary["stuck_clusters"] = [int(a) for a in res["stuck"]]
            summary["stuck_cores"] = res["stuck_cores"]
            summary["failed_pairs"] = {f"{a}->{c}": n for (a, c), n in sorted(ctx["fail_count"].items())}
            summary["solved_pairs"] = [f"{a}->{c}" for a, c in sorted(ctx["cache"])]
            # partial workload, unsolved clusters are NaN
            Q = np.full((len(labels), D.shape[1]), np.nan)
            for a, c in part.items():
                Q[ctx["groups"][a]] = ctx["cache"][a, c]
            out = os.path.splitext(P.out)[0] + "_partial.npy"
            np.save(out, Q)
            log(f"wrote {out}: {len(part)}/{len(priv)} clusters "
                f"({sum(len(ctx['groups'][a]) for a in part)}/{len(labels)} queries)")
            # best-effort MaxSMT fill for the unsolved clusters
            t_fill = time.time()
            filled, report = fill_stuck(pool, res["stuck"], part, ctx["groups"], rc,
                                        {a: pc[a]["rel_spread"] for a in priv}, r_pub,
                                        ctx["pair_cost"], centre, P, log)
            summary["time_breakdown"]["fill"] = round(time.time() - t_fill, 1)
            Qf, ok = apply_fill(Q, ctx["groups"], filled)
            base = os.path.splitext(P.out)[0]
            np.save(base + "_filled.npy", Qf)
            np.save(base + "_verified.npy", ok)
            summary["filled"] = report
            summary["verified_rows"] = int(ok.sum())
            log(f"wrote {base}_filled.npy ({int(ok.sum())}/{len(ok)} rows verified)")
    log(json.dumps(summary, indent=1))
    with open(os.path.splitext(P.out)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
