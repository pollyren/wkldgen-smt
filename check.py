"""
Exact float64 checker for a generated workload. It recomputes every statistic on the full public
base, independently of the pool and the solver, and reports which check failed for which private
cluster
"""
import numpy as np

from pool import sq_dists


def rc_exact(Q, D, k, chunk=20):
    """Exact RC of each query over the full base, mean distance over k-th nearest distance

    Args:
        Q: query vectors
        D: base vectors
        k: neighbour rank
        chunk: queries per batch, to bound memory
    Returns:
        array of RCs, one per query
    """
    out = np.empty(len(Q))
    xx = (D ** 2).sum(1)
    for s0 in range(0, len(Q), chunk):
        q = Q[s0:s0 + chunk]
        dist = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] + xx[None, :] - 2.0 * q @ D.T, 0.0))
        out[s0:s0 + chunk] = dist.mean(1) / np.partition(dist, k - 1, axis=1)[:, k - 1]
    return out


def rc_rel_err(rc, targets):
    """Relative RC error per query, treating infinite targets correctly

    An infinite target (a private query that coincides with more than k base vectors) is met only
    by an infinite RC. Plain |rc - t| / t gives NaN there, which would pass every tolerance check

    Args:
        rc: achieved RCs
        targets: target RCs
    Returns:
        array of relative errors
    """
    rc, targets = np.asarray(rc, float), np.asarray(targets, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.abs(rc - targets) / targets
    inf_t = np.isinf(targets)
    err[inf_t] = np.where(np.isinf(rc[inf_t]), 0.0, np.inf)
    return err


def check_cluster(Qa, c, rc_targets, centre, spread, C, D, k, margin, spread_tol, rc_eps):
    """Check one private cluster's generated queries against cluster membership, RC and spread

    Args:
        Qa: generated queries for the private cluster
        c: public cluster they were placed in
        rc_targets: target RC per query
        centre: the generator's center for this cluster, only used to report centre_err
        spread: absolute spread target already scaled to cluster c, or None to skip
        C: public centroids
        D: public base vectors
        k: neighbour rank for RC
        margin: required cluster membership gap in squared distance
        spread_tol: relative spread tolerance
        rc_eps: relative RC tolerance
    Returns:
        (fails, info), a list of failed checks ("cell", "rc", "spread") and a dict of measured errors
    """
    fails, info = [], {}
    # every query must sit in cluster c with at least the margin
    d2 = sq_dists(Qa, C)
    own = d2[:, c].copy()
    d2[:, c] = np.inf
    gap = d2.min(1) - own
    info["min_gap"] = float(gap.min())
    if (gap < margin).any():
        fails.append("cell")
    # worst per-query RC error, with a little slack for float noise
    rc = rc_exact(Qa, D, k)
    info["rc_err"] = float(rc_rel_err(rc, rc_targets).max())
    if info["rc_err"] > rc_eps + 1e-9:
        fails.append("rc")
    # the mean is not a target, so this is only reported
    info["centre_err"] = float(np.abs(Qa.mean(0) - centre).max())
    # spread is the mean squared distance of the queries to their own mean
    if spread is not None and len(Qa) > 1:
        got = float(((Qa - Qa.mean(0)) ** 2).sum(1).mean())
        info["spread_err"] = abs(got - spread) / spread
        if info["spread_err"] > spread_tol + 1e-9:
            fails.append("spread")
    return fails, info
