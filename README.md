# IVF Approximate Nearest Neighbor Search

An inverted-file (IVF) index for approximate k-nearest-neighbor search, implemented from scratch in NumPy (no FAISS/Annoy/etc.) and benchmarked against exact brute-force search on the [SIFT1M](http://corpus-texmex.irisa.fr/) dataset (1M 128-dimensional vectors).

The index partitions the vector space with k-means, restricts each query to its nearest few clusters, and measures the resulting speed/accuracy tradeoff as the search and index parameters change.

Course project for *Information Retrieval* (Ανάκτηση Πληροφοριών), Department of Digital Systems, University of Piraeus, 2025–26. Full write-up in [`docs/report.pdf`](docs/report.pdf).

## How it works

1. **Cluster** — run k-means (`P` centroids) on the `learn` set to partition the vector space.
2. **Index** — assign every base vector to its nearest centroid and build an inverted list per cluster, sorted by ascending distance to the centroid. That ordering is what makes in-cluster early termination possible (see below).
3. **Search** — rank the `P` clusters by distance from the query to their centroid, then scan posting lists in that order:
   - **Fixed mode** (`M` given) — scan exactly the `M` nearest clusters.
   - **Auto mode** (`M=None`) — stop scanning clusters once `k` candidates are held and the next cluster's centroid is already farther than the current k-th best distance — further clusters can't improve the result.
   - **In-cluster pruning** — within a posting list, stop as soon as a member's distance-to-centroid exceeds the current k-th best distance, since the list is sorted and nothing after it can beat that bound.

This trades exhaustive search for speed: instead of comparing a query against all 1,000,000 base vectors, it only compares against the vectors in the scanned clusters — roughly `M·(|S|/P)` distance computations instead of `|S|`, at the cost of recall.

## Results

Measured on 50 held-out SIFT1M queries against the full 1M-vector base set (see [`ivf_ann_search.ipynb`](ivf_ann_search.ipynb) for the full run).

**Exact vs. approximate search** (`k=10`, `P=100`)

| Method | QPS | Recall@10 | Avg. distances computed |
|---|---|---|---|
| Exact brute-force | 2.2 | 1.000 | 1,000,000 |
| Approximate, `M=10` | 4.2 | 0.598 | 107,442 |
| Approximate, auto stop | 29.1 | 0.356 | 12,623 |

![Exact vs approximate search](plots/plot_compare.png)

Auto mode is ~13× faster than exact search and computes ~79× fewer distances, at recall 0.356. `M=10` is the more balanced point: ~9× fewer distances than exact, recall ~0.60. Raising `P` while keeping `M` fixed improves both recall and QPS simultaneously, so the best operating point is really a joint choice of `(P, M)`, not either alone.

Unless noted otherwise below, the default parameters are `P=100`, `M=10`, `k=10`.

**Effect of `M`** (clusters probed per query, `P=100`, `k=10`) — more clusters probed trades throughput for recall, with diminishing returns: recall gains taper off past `M=5` while cost keeps growing linearly:

| M | QPS | Recall@10 |
|---|---|---|
| 1 | 22.6 | 0.342 |
| 2 | 12.1 | 0.444 |
| 5 | 5.8 | 0.574 |
| 10 | 3.2 | 0.598 |
| 20 | 1.7 | 0.606 |

![QPS and recall vs M](plots/plot_vary_M.png)

**Effect of `P`** (number of clusters, `M=10`, `k=10`) — more clusters means smaller, more targeted lists per query:

| P | QPS | Recall@10 |
|---|---|---|
| 50 | 2.0 | 0.510 |
| 100 | 3.4 | 0.610 |
| 200 | 6.1 | 0.686 |

![QPS and recall vs P](plots/plot_vary_P.png)

**Effect of `k`** (`M=10`, `P=100`) — the number of distances computed stays constant (it's set by `M` and `P`, not `k`), but recall rises with `k` since a larger candidate set is more likely to already contain the true neighbors that fall within the scanned clusters:

| k | QPS | Recall@k |
|---|---|---|
| 1 | 4.9 | 0.300 |
| 5 | 4.2 | 0.472 |
| 10 | 3.7 | 0.598 |
| 20 | 3.1 | 0.701 |
| 50 | 3.0 | 0.790 |
| 100 | 2.5 | 0.857 |

![QPS and recall vs k](plots/plot_vary_k.png)

**Effect of dataset size** (`M=10`, `k=10`, `P=100`) — QPS drops as the base set grows, since each cluster ends up with more members to scan:

| \|S\| | QPS | Recall@10 |
|---|---|---|
| 100,000 | 25.5 | 0.108 |
| 250,000 | 12.0 | 0.198 |
| 500,000 | 6.3 | 0.324 |
| 750,000 | 4.9 | 0.468 |
| 1,000,000 | 4.0 | 0.598 |

![QPS and recall vs dataset size](plots/plot_vary_size.png)

> **Caveat on recall in this experiment:** ground truth is computed against the *full* 1M-vector base set. When searching a smaller subset, many of those ground-truth neighbors aren't in the subset at all — the metric isn't measuring the algorithm getting worse, it's partly measuring neighbors that don't exist in the smaller search space. So recall values here are **not directly comparable across different `|S|`**; only the QPS trend is.

A full write-up and analysis is in [`docs/report.pdf`](docs/report.pdf).

## Project structure

```
.
├── ivf_ann_search.ipynb   # index construction, search, and all benchmarks
├── plots/                 # generated benchmark charts
├── docs/
│   └── report.pdf         # written report
├── requirements.txt
└── LICENSE
```

## Setup

```bash
pip install -r requirements.txt
```

Download the [ANN_SIFT1M](http://corpus-texmex.irisa.fr/) dataset and extract it into a `sift/` folder at the repo root, so that:

```
sift/sift_base.fvecs
sift/sift_query.fvecs
sift/sift_learn.fvecs
sift/sift_groundtruth.ivecs
```

Then open [`ivf_ann_search.ipynb`](ivf_ann_search.ipynb) and run all cells.

## Notes on the benchmarks

- Benchmarks are run over the first 50 queries of the 10,000-query SIFT1M query set (not the full set), for runtime reasons — see the notebook for the exact evaluation loop.
- The `P` sweep rebuilds each index from a 20,000-vector subsample of the learn set (rather than the full 100,000), independent of the `P=100` index used everywhere else in the notebook.
- K-means centroid initialization is unseeded (`np.random.choice` with no fixed seed), so re-running the notebook will reproduce the same trends but not bit-identical numbers.
- The `P=100, M=10, k=10` operating point appears in every table above (the main comparison, and as one row in each sweep), each measured independently in its own notebook cell. QPS is wall-clock (`time.time()`) and varies ~20–30% between these measurements due to system load and timing noise, not an algorithmic difference — so QPS should be read as a **trend within each table**, not as a bit-comparable number across separate cells. Recall is more stable (0.598 in four of the five tables); the P-sweep's 0.610 is the one exception, and that's the different-learn-subsample effect noted above, not measurement noise.

## References

1. S. Lloyd. "Least squares quantization in PCM." *IEEE Trans. Information Theory*, 1982. (k-means)
2. J. Johnson, M. Douze, H. Jégou. "Billion-scale similarity search with GPUs (FAISS)." *IEEE Trans. Big Data*, 2019. (IVF index reference)
3. NumPy (van der Walt et al., 2011) and Matplotlib (Hunter, 2007).

## License

MIT — see [LICENSE](LICENSE).
