# (Somewhat) synthesising vector search workloads with SMT

Generates a synthetic query workload on a public dataset that matches the summary statistics of a private workload, using Z3.

## Setup

    pip install -r requirements.txt

## Usage

Compute the statistics of the private workload:

    python3 stats.py --data datasets/siftsmall --name siftsmall --out stats.json

Generate a workload with those statistics on the public dataset:

    python3 workload.py --stats stats.json --data datasets/sift10k --name sift10k --out q.npy

## Files

| file | role |
|---|---|
| `stats.py` | workload statistics |
| `workload.py` | main loop: mapping, assignment, refinement |
| `pool.py` | candidate pool, gradient descent on RC |
| `mapping.py` | step 1, private to public cluster mapping |
| `selector.py` | step 2, candidate assignment with unsat cores |
| `check.py` | exact checker |
| `fill.py` | MaxSMT fill for unsolved clusters |
| `prep_dataset.py` | converts GloVe and Deep to `.fvecs` |

## Datasets

Each dataset is a directory with `<name>_base.fvecs` and `<name>_query.fvecs`, passed as
`--data DIR --name NAME`. `datasets/` already contains siftsmall and SIFT10k.

**SIFT1M**:

    curl -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
    tar -xzf sift.tar.gz -C datasets          # datasets/sift/sift_{base,query}.fvecs
    python3 stats.py --data datasets/sift --name sift --out sift1m_stats.json

**GloVe-25**:

    curl -O http://ann-benchmarks.com/glove-25-angular.hdf5
    python3 prep_dataset.py hdf5 glove-25-angular.hdf5 --name glove25 --out datasets/glove25

**Deep1M**:

    curl -r 0-384000007 -o base.1M.fbin \
        https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin
    curl -O https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin
    python3 prep_dataset.py fbin base.1M.fbin query.public.10K.fbin --n-base 1000000 \
        --name deep1m --out datasets/deep1m
