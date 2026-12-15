"""Best-effort fill, with MaxSMT, for the private clusters a run could not place

Z3 Optimize maps the stuck clusters onto public clusters the partial map leaves free, gradient
descent adds candidates for RCs the pool does not reach, and one MaxSMT problem per group picks a
candidate for every query, first keeping the spread as close to its window as possible and then
getting as many RCs within tolerance as possible. Each filled cluster is then checked exactly and
counts as verified if it meets every tolerance. Run on a finished run with:
python fill.py --run runs/v5_cross --data datasets/sift10k --name sift10k
"""
import argparse
import json
import os
import time

import numpy as np
import z3

from check import check_cluster, rc_exact, rc_rel_err
from pool import Pool, sq_dists
from selector import cand_cap, spread_units
from stats import base_radius, kmeans, load


def subset_spread(spread, k, n):
    """Expected spread of k of a cluster's n points (same as workload.subset_spread)"""
    return spread * (k - 1) / k * n / (n - 1)


def map_free(stuck, free, cost):
    """Map the stuck private clusters one-to-one onto free public clusters at least total cost

    Args:
        stuck: private cluster ids to place
        free: public cluster ids not used by the partial map
        cost: cost[a][c], the cost of pairing private a with public c
    Returns:
        dict {private: public}, or None if there are too few free clusters or Z3 finds no map
    """
    if len(free) < len(stuck):
        return None
    p = {(a, c): z3.Bool(f"f_{a}_{c}") for a in stuck for c in free}
    o = z3.Optimize()
    # every stuck cluster gets exactly one public cluster, and no public cluster is shared
    for a in stuck:
        o.add(z3.PbEq([(p[a, c], 1) for c in free], 1))
    for c in free:
        o.add(z3.PbLe([(p[a, c], 1) for a in stuck], 1))
    o.minimize(z3.Sum([z3.If(p[a, c], int(cost[a][c]), 0) for a in stuck for c in free]))
    if o.check() != z3.sat:
        return None
    m = o.model()
    return {a: c for (a, c), v in p.items() if z3.is_true(m.eval(v))}


def select_maxsmt(query_ids, rc_targets, pool, c, spread, spread_tol, rc_eps, max_cand, term_budget,
                  timeout, exclude=(), fixed=None, seed=0):
    """Pick one candidate per query, getting as close to the RC and spread targets as Z3 can

    Args:
        query_ids: indices of the private queries to assign
        rc_targets: target RC of each of those queries
        pool: candidate pool
        c: public cluster to pick from
        spread: target spread in cluster c's units, or None for no spread objective
        spread_tol: relative width of the spread window
        rc_eps: relative RC tolerance
        max_cand: most candidates per query
        term_budget: rough cap on the number of pair terms in the spread sum
        timeout: Z3 timeout in seconds
        exclude: candidate ids already taken
        fixed: vectors already chosen for earlier groups of the cluster, counted in the spread
        seed: seed for sampling candidates
    Returns:
        dict {query: candidate id}, or None if Z3 returns no full model in time
    """
    rng = np.random.default_rng(seed)
    query_ids = [int(i) for i in query_ids]
    rc_targets = np.asarray(rc_targets, dtype=float)
    F = np.zeros((0, pool.X.shape[1])) if fixed is None else np.asarray(fixed, dtype=float)
    ids_c = np.setdiff1d(pool.ids(c), np.asarray(list(exclude), dtype=int))
    K = cand_cap(len(query_ids), max_cand, term_budget)
    # every query gets K candidates so it can always be assigned, sampled from those within
    # tolerance when there are enough, and close[i] marks the ones that satisfy its RC
    cand, close = {}, {}
    for r, i in enumerate(query_ids):
        err = np.abs(pool.rc[ids_c] - rc_targets[r]) / rc_targets[r]
        ids = ids_c[err <= rc_eps]
        if len(ids) > K:
            ids = rng.choice(ids, K, replace=False)
        else:                                      # top up with the closest candidates outside the tolerance
            ids = np.concatenate([ids, ids_c[np.argsort(np.where(err <= rc_eps, np.inf, err))[:K - len(ids)]]])
        cand[i] = [int(j) for j in np.sort(ids)]
        close[i] = [j for j in cand[i] if abs(pool.rc[j] - rc_targets[r]) <= rc_eps * rc_targets[r]]

    # lexicographic priority, so the spread objective is settled before the RC count
    o = z3.Optimize()
    o.set("timeout", int(timeout * 1000))
    o.set(priority="lex")
    y = {(i, j): z3.Bool(f"y_{i}_{j}") for i in query_ids for j in cand[i]}
    users = {}
    for (i, j), v in y.items():
        users.setdefault(j, []).append(v)
    for i in query_ids:                            # hard, each query gets exactly one candidate
        o.add(z3.PbEq([(y[i, j], 1) for j in cand[i]], 1))
    for vs in users.values():                      # hard, each candidate is used at most once
        if len(vs) > 1:
            o.add(z3.AtMost(*vs, 1))
    if spread and len(query_ids) + len(F) > 1:     # first objective, spread error
        # dev is how far the integer spread sum S lies outside [lo, hi], 0 inside the window
        lin, pair, lo, hi = spread_units(query_ids, cand, pool, F, spread, spread_tol)
        S = z3.Sum([z3.If(y[q], w, 0) for q, w in lin.items()] +
                   [z3.If(z3.And(y[q], y[q2]), w, 0) for (q, q2), w in pair.items()] + [z3.IntVal(0)])
        dev = z3.Int("spread_dev")
        o.add(dev >= 0, dev >= lo - S, dev >= S - hi)
        o.minimize(dev)
    for i in query_ids:                            # second objective, number of RCs within tolerance
        if close[i]:
            o.add_soft(z3.Or([y[i, j] for j in close[i]]), 1, "rc")
    o.check()
    try:                                           # on a timeout, keep the best model so far
        m = o.model()
    except z3.Z3Exception:
        return None
    choice = {i: j for (i, j), v in y.items() if z3.is_true(m.eval(v, model_completion=True))}
    return choice if len(choice) == len(query_ids) else None


def fill_stuck(pool, stuck, part, groups, rc, rel_spread, r_pub, cost, centre, P, log):
    """Fill every stuck private cluster on a free public cluster as well as MaxSMT allows

    Args:
        pool: candidate pool, extended in place
        stuck: private cluster ids with no solution
        part: partial map {private: public} of the solved clusters
        groups: query indices of each private cluster
        rc: target RC of every query
        rel_spread: relative spread of each private cluster, None if it has no spread
        r_pub: RMS radius of each public cluster
        cost: cost[a][c] of pairing private a with public c
        centre: function (a, c) giving the centre to generate around
        P: options, needs rc_eps, spread_tol, exact_group, exact_group_tol, term_budget,
            fill_timeout, max_cand, chains and spread_slack
        log: function taking a log line
    Returns:
        (filled, report), filled maps a private cluster to (public cluster, its queries, verified)
        and report holds the measured errors of each cluster
    """
    M = len(pool.C)
    free = [c for c in range(M) if c not in set(part.values())]
    fmap = map_free(stuck, free, cost)
    out, report = {}, {}
    if fmap is None:
        log("fill: not enough free public clusters")
        return out, report
    # candidates made here get their own owner tag
    pool.tag = -2
    for a, c in sorted(fmap.items()):
        t0 = time.time()
        ids = np.asarray(groups[a])
        spread = rel_spread[a] * r_pub[c] ** 2 if rel_spread[a] is not None else None
        mu = centre(a, c)
        bare = [i for i in ids if len(pool.compatible(c, rc[i], P.rc_eps)) == 0]
        if bare:                                   # gradient descent for RCs the pool does not reach
            pool.descend_targets(c, rc[bare], mu, spread=spread, eps=P.rc_eps, chains=P.chains,
                                 shell=bool(spread))
        # split a large cluster into groups that each cover the RC range, hardest (highest RC) first
        g_list = [ids]
        if len(ids) > P.exact_group:
            g = int(np.ceil(len(ids) / P.exact_group))
            order = np.argsort(rc[ids])
            g_list = [np.sort(ids[order[k::g]]) for k in range(g)]
            g_list.sort(key=lambda gg: -rc[gg].max())
        chosen, choice, used = [], {}, set()
        for gi, g_ids in enumerate(g_list):
            # earlier groups stay fixed, intermediate groups aim at the expected spread of a
            # subset with a looser window that tightens to spread_tol at the last group
            fixed = pool.X[[choice[i] for i in chosen]] if chosen else None
            sp_k = spread if (gi == len(g_list) - 1 or not spread) else \
                subset_spread(spread, len(chosen) + len(g_ids), len(ids))
            k = len(chosen) + len(g_ids)
            tol = P.spread_tol + (P.exact_group_tol - P.spread_tol) * (1 - k / len(ids))
            got = select_maxsmt(g_ids, rc[g_ids], pool, c, sp_k, tol * P.spread_slack, P.rc_eps,
                                P.max_cand, P.term_budget, P.fill_timeout, exclude=used, fixed=fixed)
            log(f"fill {a} -> {c} group {gi}: {'model' if got else 'no model'} ({time.time() - t0:.0f}s so far)")
            if got is None:
                break
            choice.update(got)
            used.update(got.values())
            chosen += [int(i) for i in g_ids]
        if len(chosen) != len(ids):
            report[int(a)] = {"public": int(c), "filled": False}
            continue
        # recompute the statistics exactly, a fill that meets every tolerance counts as verified
        Qa = pool.X[[choice[i] for i in ids]]
        fails, info = check_cluster(Qa, c, rc[ids], mu, spread, pool.C, pool.D, pool.k, pool.margin,
                                    P.spread_tol, P.rc_eps)
        rerr = rc_rel_err(rc_exact(Qa, pool.D, pool.k), rc[ids])
        out[a] = (c, Qa, not fails)
        report[int(a)] = {"public": int(c), "verified": not fails, "fails": fails,
                          "rc_err_max": float(rerr.max()), "rc_err_median": float(np.median(rerr)),
                          "queries_rc_within_eps": int((rerr <= P.rc_eps + 1e-9).sum()),
                          "n": int(len(ids)), "spread_err": info.get("spread_err"),
                          "time": time.time() - t0}
        log(f"fill {a} -> {c}: {'VERIFIED' if not fails else 'approximate'}; RC within "
            f"{P.rc_eps:.0%} for {report[int(a)]['queries_rc_within_eps']}/{len(ids)} queries, max RC err "
            f"{rerr.max():.1%}, spread err {info.get('spread_err', 0):.1%} ({time.time() - t0:.0f}s)")
    pool.tag = -1
    return out, report


def apply_fill(Q_partial, groups, filled):
    """Write the filled clusters into a partial workload

    Args:
        Q_partial: partial workload, NaN rows for queries of stuck clusters
        groups: query indices of each private cluster
        filled: first output of fill_stuck
    Returns:
        (Q, ok), the full workload and a mask of rows that passed the exact check
    """
    Q = Q_partial.copy()
    ok = ~np.isnan(Q_partial).any(1)
    for a, (c, Qa, verified) in filled.items():
        Q[groups[a]] = Qa
        ok[groups[a]] = verified
    return Q, ok


def main():
    """Fill the stuck clusters of a finished run and save q_filled.npy, q_verified.npy and fill_summary.json"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with q_partial.npy, q_summary.json, pool.npz")
    ap.add_argument("--stats", default="siftsmall_stats.json")
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rc-eps", type=float, default=0.05)
    ap.add_argument("--spread-tol", type=float, default=0.05)
    ap.add_argument("--exact-group", type=int, default=4)
    ap.add_argument("--exact-group-tol", type=float, default=0.15)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--spread-slack", type=float, default=0.9)
    ap.add_argument("--term-budget", type=int, default=20_000)
    ap.add_argument("--max-cand", type=int, default=50)
    ap.add_argument("--fill-timeout", type=float, default=30)
    ap.add_argument("--margin-rel", type=float, default=1e-5)
    P = ap.parse_args()
    log = lambda s: print(s, flush=True)

    # private statistics and the public clustering
    st = json.load(open(P.stats))
    labels = np.array(st["per_query"]["cluster"])
    rc = np.array(st["per_query"]["rc"])
    pc = {e["cluster"]: e for e in st["per_cluster"]}
    priv = sorted(set(labels.tolist()))
    groups = {a: np.nonzero(labels == a)[0] for a in priv}
    D, _ = load(P.data, P.name)
    C = kmeans(D, st["M"])
    margin = P.margin_rel * float(np.median(sq_dists(D, C).min(1)))
    r_pub = base_radius(D, C)
    # the run's pool and partial map
    pool = Pool(D, C, st["k"], margin)
    pool.load(os.path.join(P.run, "pool.npz"))
    summ = json.load(open(os.path.join(P.run, "q_summary.json")))
    part = {int(a): int(c) for a, c in summ["partial_pi"].items()}
    stuck = [int(a) for a in summ["stuck_clusters"]]
    # pairing cost, the percentage of a's queries whose RC has fewer than 5 initial candidates in c
    init = pool.owner == -1
    cost = {a: [int(round(100 * np.mean([np.sum(init & (pool.cell == c) &
                                                (np.abs(pool.rc - r) <= P.rc_eps * r)) < 5
                                         for r in rc[groups[a]]]))) for c in range(len(C))] for a in priv}
    centre = lambda a, c: np.round(C[c])
    filled, report = fill_stuck(pool, stuck, part, groups, rc, {a: pc[a]["rel_spread"] for a in priv},
                                r_pub, cost, centre, P, log)
    Q, ok = apply_fill(np.load(os.path.join(P.run, "q_partial.npy")), groups, filled)
    np.save(os.path.join(P.run, "q_filled.npy"), Q)
    np.save(os.path.join(P.run, "q_verified.npy"), ok)
    json.dump({"filled": report, "verified_rows": int(ok.sum())},
              open(os.path.join(P.run, "fill_summary.json"), "w"), indent=1)
    log(f"wrote {P.run}/q_filled.npy ({int(ok.sum())}/{len(ok)} rows verified)")


if __name__ == "__main__":
    main()
