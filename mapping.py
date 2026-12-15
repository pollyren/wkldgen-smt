"""Step 1: map private clusters one-to-one onto public clusters with Z3

The function solve_pi finds a full injective map that avoids pairs step 2 has blocked. With costs, it
first bisects on the worst-pair cost tau and then lets z3.Optimize minimise the total cost under that
tau, while pinning pairs step 2 has already solved so only failed clusters move. The function
best_partial gives the largest partial map over solved pairs, used when no full workload is found
"""
import z3


def _pi_model(priv, M, allowed, solver):
    """Add injective map constraints over the allowed pairs to solver

    Args:
        priv: private cluster ids
        M: number of public clusters
        allowed: (a, c) pairs that may be used
        solver: Z3 solver or optimizer to add the constraints to
    Returns:
        dict {(a, c): Bool} with one variable per allowed pair
    """
    p = {(a, c): z3.Bool(f"p_{a}_{c}") for a, c in allowed}
    # every private cluster gets exactly one public cluster, false when it has no allowed pair
    for a in priv:
        solver.add(z3.PbEq([(p[a, c], 1) for c in range(M) if (a, c) in p] or [(z3.BoolVal(False), 1)], 1))
    # no public cluster hosts two private clusters, since they would share candidates
    for c in range(M):
        vs = [(p[a, c], 1) for a in priv if (a, c) in p]
        if len(vs) > 1:
            solver.add(z3.PbLe(vs, 1))
    return p


def _read(m, p):
    """Read the map {a: c} out of a model"""
    return {a: c for (a, c), v in p.items() if z3.is_true(m.eval(v, model_completion=True))}


def solve_pi(priv, M, facts, cost=None, timeout=60, keep=None, size=None, check_timeout=10):
    """Find an injective map from private to public clusters that avoids blocked pairs and is cheap

    Args:
        priv: private cluster ids
        M: number of public clusters
        facts: fact store, its "pair_blocked" facts are left out of the encoding
        cost: cost[a][c] as non-negative ints, or None to return any full map
        timeout: seconds for the final Optimize call
        keep: pairs step 2 has already solved, pinned where possible
        size: number of queries per private cluster, default 1 each
        check_timeout: seconds for each bisection and pin check
    Returns:
        dict {a: c}, or None if no full map exists
    """
    blocked = {tuple(f["args"]) for f in facts.of("pair_blocked")}
    pairs = [(a, c) for a in priv for c in range(M) if (a, c) not in blocked]
    size = size or {a: 1 for a in priv}
    s = z3.Solver()                                # full map without costs, default solver
    p = _pi_model(priv, M, pairs, s)
    if s.check() != z3.sat:
        return None
    best = _read(s.model(), p)
    # pin the largest partial map over solved pairs so solved clusters stay put, and when the pins
    # rule out a full map, release the smallest pinned cluster from the unsat core and retry
    pins = []
    if keep:
        pins = sorted(best_partial(priv, M, [q for q in keep if q not in blocked], size).items())
        s.set("timeout", int(check_timeout * 1000))
        s.set("core.minimize", True)
        while pins:
            r = s.check(*[p[q] for q in pins])
            if r == z3.sat:
                best = _read(s.model(), p)
                break
            if r == z3.unknown:                    # timed out, drop all pins
                pins = []
                break
            core = {str(x) for x in s.unsat_core()}
            conflict = [q for q in pins if str(p[q]) in core] or pins
            drop = min(conflict, key=lambda q: size[q[0]])
            pins = [q for q in pins if q != drop]
    if not cost:
        return best
    # near the threshold the instance is pigeonhole-hard to refute, so a timed out check counts as
    # infeasible, which can only make tau larger
    taus = sorted({cost[a][c] for a, c in pairs})
    lo, hi = 0, len(taus) - 1
    while lo < hi:                                 # bisection on the worst-pair cost tau
        mid = (lo + hi) // 2
        s = z3.Solver()
        s.set("timeout", int(check_timeout * 1000))
        p = _pi_model(priv, M, [(a, c) for a, c in pairs if cost[a][c] <= taus[mid]], s)
        if all(q in p for q in pins) and s.check(*[p[q] for q in pins]) == z3.sat:
            hi, best = mid, _read(s.model(), p)
        else:
            lo = mid + 1
    # minimise the total cost under tau, proving the optimum is slow with many clusters so keep
    # whatever model Optimize has when it times out, if it beats the bisection's map
    o = z3.Optimize()
    o.set("timeout", int(timeout * 1000))
    p = _pi_model(priv, M, [(a, c) for a, c in pairs if cost[a][c] <= taus[lo]], o)
    for q in pins:
        o.add(p[q])
    o.minimize(z3.Sum([z3.If(v, cost[a][c], 0) for (a, c), v in p.items()]))
    o.check()
    try:
        m = _read(o.model(), p)
        if len(m) == len(priv) and sum(cost[a][c] for a, c in m.items()) <= \
                sum(cost[a][c] for a, c in best.items()):
            best = m
    except z3.Z3Exception:
        pass
    return best


def best_partial(priv, M, good, size=None):
    """Find the injective partial map over solved pairs that covers the most queries

    Args:
        priv: private cluster ids
        M: number of public clusters
        good: solved (a, c) pairs to choose from
        size: number of queries per private cluster, default 1 each
    Returns:
        dict {a: c} over the chosen pairs
    """
    size = size or {a: 1 for a in priv}
    s = z3.Optimize()
    p = {(a, c): z3.Bool(f"g_{a}_{c}") for a, c in good}
    # at most one pair per private cluster and per public cluster
    for a in priv:
        s.add(z3.PbLe([(p[a2, c], 1) for a2, c in good if a2 == a] or [(z3.BoolVal(False), 1)], 1))
    for c in range(M):
        s.add(z3.PbLe([(p[a, c2], 1) for a, c2 in good if c2 == c] or [(z3.BoolVal(False), 1)], 1))
    s.maximize(z3.Sum([z3.If(v, size[a], 0) for (a, _), v in p.items()] or [z3.IntVal(0)]))
    s.check()
    m = s.model()
    return {a: c for (a, c), v in p.items() if z3.is_true(m.eval(v, model_completion=True))}
