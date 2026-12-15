"""Compute the summary statistics of a private workload that the generator has to match

Per query it records the relative contrast at k (mean distance to the base divided by the distance
to the k-th nearest base vector) and the k-means cluster of the base the query falls in, with
M = ceil(sqrt(#queries)) clusters. Per cluster it records the relative spread (mean squared distance
of the cluster's queries to their mean, divided by the cluster's squared RMS radius) and the centre
ratio (distance of the query mean from the centroid over the radius), so no private vector is
written out. Run with: python stats.py [--data DIR] [--name NAME] [--k 10] [--n-queries N] [--out FILE]
"""
import argparse
import json
import os
import faiss
import numpy as np

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "siftsmall")


# i/o
def read_fvecs(path):
    """Read an .fvecs file into a float64 array, one row per vector"""
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:].view(np.float32).astype(np.float64)


def load(data_dir, name="siftsmall"):
    """Load a dataset's base and query vectors

    Args:
        data_dir: directory holding the .fvecs files
        name: dataset name, the files are <name>_base.fvecs and <name>_query.fvecs
    Returns:
        (D, Q), the base and query vectors
    """
    D = read_fvecs(os.path.join(data_dir, f"{name}_base.fvecs"))
    Q = read_fvecs(os.path.join(data_dir, f"{name}_query.fvecs"))
    return D, Q


def f32(X):
    """Convert to contiguous float32 for Faiss"""
    return np.ascontiguousarray(X, dtype=np.float32)


# per-query statistics
def mean_dist(Q, D, chunk=10_000):
    """Exact mean Euclidean distance from each query to every base vector

    Args:
        Q: query vectors
        D: base vectors
        chunk: number of base vectors handled per step
    Returns:
        array with one mean distance per query
    """
    qq = (Q ** 2).sum(1)[:, None]
    total = np.zeros(len(Q))
    # go through the base in chunks so the distance matrix fits in memory
    for s in range(0, len(D), chunk):
        X = D[s:s + chunk]
        d2 = qq + (X ** 2).sum(1)[None, :] - 2.0 * Q @ X.T
        total += np.sqrt(np.maximum(d2, 0.0)).sum(1)
    return total / len(D)


def kth_nn_dist(Q, D, k):
    """Exact distance from each query to its k-th nearest base vector

    Args:
        Q: query vectors
        D: base vectors
        k: which neighbour to measure to
    Returns:
        array with one distance per query
    """
    index = faiss.IndexFlatL2(D.shape[1])
    index.add(f32(D))
    d2, _ = index.search(f32(Q), k)
    return np.sqrt(np.maximum(d2[:, k - 1].astype(np.float64), 0.0))


def relative_contrast(Q, D, k):
    """Relative contrast of each query, mean distance to the base over the k-th neighbour distance

    Args:
        Q: query vectors
        D: base vectors
        k: neighbour used in the denominator
    Returns:
        array with one RC per query
    """
    return mean_dist(Q, D) / kth_nn_dist(Q, D, k)


def kmeans(D, M, iters=50, seed=0):
    """Run Faiss k-means on the base vectors

    Args:
        D: base vectors
        M: number of clusters
        iters: k-means iterations
        seed: random seed
    Returns:
        (M, d) array of centroids
    """
    km = faiss.Kmeans(D.shape[1], M, niter=iters, seed=seed, verbose=False)
    km.train(f32(D))
    return km.centroids.astype(np.float64)


def nearest_cluster(Q, C):
    """Find the nearest centroid of each vector

    Args:
        Q: vectors to label
        C: centroids
    Returns:
        array of cluster indices, one per vector
    """
    index = faiss.IndexFlatL2(C.shape[1])
    index.add(f32(C))
    _, idx = index.search(f32(Q), 1)
    return idx[:, 0]


# per-cluster statistics
def per_cluster_query_stats(Q, labels, M):
    """Compute the mean of each cluster's queries and their spread around that mean

    Args:
        Q: query vectors
        labels: cluster index of each query
        M: number of clusters
    Returns:
        (means, spreads), lists indexed by cluster, the spread being the mean squared distance to
        the mean. Clusters with no queries get None for both
    """
    means, spreads = [], []
    for c in range(M):
        Qc = Q[labels == c]
        if len(Qc) == 0:
            means.append(None)
            spreads.append(None)
            continue
        mu = Qc.mean(0)
        means.append(mu)
        spreads.append(float(((Qc - mu) ** 2).sum(1).mean()))
    return means, spreads


def base_radius(D, C):
    """RMS distance of each cluster's base vectors to its centroid

    Args:
        D: base vectors
        C: centroids
    Returns:
        array with one radius per cluster
    """
    lab = nearest_cluster(D, C)
    return np.array([np.sqrt(((D[lab == c] - C[c]) ** 2).sum(1).mean()) for c in range(len(C))])


def main():
    """Compute the statistics of a dataset's queries and write them as JSON"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DIR)
    ap.add_argument("--name", default="siftsmall")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-queries", type=int, default=None, help="use only the first N queries")
    ap.add_argument("--out", default=None, help="output file (default <name>_stats.json)")
    args = ap.parse_args()

    # the first N queries act as the private workload, with about sqrt(#queries) queries per cluster
    D, Q = load(args.data, args.name)
    if args.n_queries:
        Q = Q[:args.n_queries]
    M = int(max(1, np.ceil(np.sqrt(len(Q)))))
    print(f"base {D.shape}, queries {Q.shape}, k = {args.k}, M = {M}")

    # per-query and per-cluster statistics
    rc = relative_contrast(Q, D, args.k)
    C = kmeans(D, M)
    labels = nearest_cluster(Q, C)
    means, spreads = per_cluster_query_stats(Q, labels, M)
    radius = base_radius(D, C)
    counts = np.bincount(labels, minlength=M)

    # print a per-cluster table for a quick look
    print(f"rc: min {rc.min():.3f}  median {np.median(rc):.3f}  max {rc.max():.3f}")
    print(f"\n{'cluster':>7s} {'#q':>4s} {'radius':>8s} {'centre_ratio':>13s} {'rel_spread':>11s}")
    for c in range(M):
        if counts[c] == 0:
            print(f"{c:7d} {0:4d} {radius[c]:8.1f} {'-':>13s} {'-':>11s}")
            continue
        off = np.linalg.norm(means[c] - C[c]) / radius[c]
        print(f"{c:7d} {counts[c]:4d} {radius[c]:8.1f} {off:13.3f} {spreads[c] / radius[c] ** 2:11.4f}")

    # divide by the radius so the numbers carry over to a public dataset of any scale,
    # a single query has no spread so it gets None
    def entry(c):
        if counts[c] == 0:
            return {"cluster": c, "n": 0, "rel_spread": None, "centre_ratio": None}
        return {"cluster": c, "n": int(counts[c]),
                "rel_spread": spreads[c] / radius[c] ** 2 if counts[c] > 1 else None,
                "centre_ratio": float(np.linalg.norm(means[c] - C[c]) / radius[c])}
    out = args.out or f"{args.name}_stats.json"
    with open(out, "w") as f:
        json.dump({"k": args.k, "M": M,
                   "per_query": {"rc": rc.tolist(), "cluster": labels.tolist()},
                   "per_cluster": [entry(c) for c in range(M)]}, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
