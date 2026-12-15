"""Convert GloVe or Deep into the <name>_base.fvecs and <name>_query.fvecs files the pipeline reads

These are cosine datasets with float coordinates, while the pipeline works in L2 on an integer grid
like SIFT. Each vector is normalised to unit length, where L2 order matches cosine order, then
scaled by --scale and rounded. With --scale 1000 rounding moves a unit vector by at most
sqrt(d)/2000 (about 0.005 for d=100), far below nearest-neighbour distances on these datasets

    python prep_dataset.py hdf5 glove-25-angular.hdf5 --name glove25 --out DIR
    python prep_dataset.py fbin base.1M.fbin query.public.10K.fbin --n-base 1000000 --name deep1m --out DIR
"""
import argparse
import os

import numpy as np


def write_fvecs(path, X):
    """Write vectors as .fvecs, each row prefixed by its dimension as an int32

    Args:
        path: output file
        X: (n, d) array of vectors
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    n, d = X.shape
    out = np.empty((n, d + 1), dtype=np.float32)
    # store the int32 dimension bit for bit in the first float column
    out[:, 0] = np.array([d], dtype=np.int32).view(np.float32)[0]
    out[:, 1:] = X
    out.tofile(path)


def read_fbin(path, n=None):
    """Read a big-ann-benchmarks .fbin file (int32 n, int32 d, then n*d float32)

    Args:
        path: input file
        n: read at most this many rows, so a partial download of the first n rows also works
    Returns:
        (n, d) float32 array
    """
    with open(path, "rb") as f:
        n_file, d = np.fromfile(f, dtype=np.int32, count=2)
        n = int(min(n_file, n) if n else n_file)
        X = np.fromfile(f, dtype=np.float32, count=n * d)
    assert X.size == n * d, f"{path}: expected {n * d} floats, got {X.size}"
    return X.reshape(n, d)


def to_grid(X, scale):
    """Normalise vectors to unit length, scale them and round to the integer grid

    Args:
        X: vectors
        scale: length of each vector before rounding
    Returns:
        (grid vectors, number of zero vectors dropped)
    """
    X = np.asarray(X, dtype=np.float64)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    # zero vectors have no direction under cosine, so drop them
    keep = norm[:, 0] > 0
    X = X[keep] / norm[keep]
    return np.round(X * scale), int((~keep).sum())


def main():
    """Read the dataset, put it on the grid and write the two .fvecs files"""
    ap = argparse.ArgumentParser()
    ap.add_argument("fmt", choices=["hdf5", "fbin"])
    ap.add_argument("files", nargs="+", help="hdf5: one ann-benchmarks file; fbin: base then query")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-base", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1000.0)
    P = ap.parse_args()
    # ann-benchmarks hdf5 holds base and queries as train and test
    if P.fmt == "hdf5":
        import h5py
        with h5py.File(P.files[0], "r") as f:
            D, Q = np.array(f["train"]), np.array(f["test"])
    else:
        D, Q = read_fbin(P.files[0], P.n_base), read_fbin(P.files[1])
    if P.n_base:
        D = D[:P.n_base]
    D, zd = to_grid(D, P.scale)
    Q, zq = to_grid(Q, P.scale)
    os.makedirs(P.out, exist_ok=True)
    write_fvecs(os.path.join(P.out, f"{P.name}_base.fvecs"), D)
    write_fvecs(os.path.join(P.out, f"{P.name}_query.fvecs"), Q)
    print(f"{P.name}: base {D.shape} (dropped {zd} zero vectors), queries {Q.shape} (dropped {zq}), "
          f"coords in [{D.min():.0f}, {D.max():.0f}]")


if __name__ == "__main__":
    main()
