# ACORN Fig 7a Filtered ANNS Benchmark with DEG

This example reproduces the filtered Approximate Nearest Neighbor Search (ANNS) benchmark from **[ACORN](https://arxiv.org/pdf/2403.04871v1)** (`demos/bench_fig7a.cpp`) using the Dynamic Exploration Graph (**DEG**) and its native bitset `deglib.search.Filter`.

## Experiment Setup (ACORN Fig 7a)

- **Datasets**:
  - `sift1m`: SIFT1M (`1,000,000` base vectors, `10,000` queries, `128`-d, L2), synthetic uniform attributes in $[1, \gamma]$ ($\gamma = 12$).
  - `paper`: NHQ Paper (`~2.03M` base vectors, `10,000` queries, `200`-d, L2, auto-downloaded via `gdown` from [YujianFu97/NHQ](https://github.com/YujianFu97/NHQ)), synthetic uniform attributes in $[1, \gamma]$.
  - `laion`: LAION-400M 1M shard (`1,000,000` normalized CLIP image vectors, `1,000` queries, `512`-d, L2, auto-downloaded from `deploy.laion.ai`), regex caption filters from `metadata_1.parquet` (~0.056 avg selectivity, matching Fig. 8c).
  - `synthetic`: Synthetic uniform `128`-d dataset (`50,000` base vectors, `1,000` queries) for fast local testing.
- **Ground Truth**: Exact filtered Top-10 (`Recall@10`) over matching records, cached to disk after the first run.
- **Algorithms**:
  - `deg-filtered`: Native bitset-filtered graph traversal via `searcher.search(..., filter_labels=...)` (`deglib.searcher`) with precomputed `deglib.search.Filter` instances per attribute value.
  - `deg-postfilter`: Over-searches `k * gamma` (`120`) unfiltered candidates and post-filters by attribute (analogous to `HNSW Postfilter` in `bench_fig7a.cpp`).

## Quick Start

### 1. Environment Setup

```bash
cd examples/acorn
uv sync
```

### 2. Run Benchmark

```bash
# Quick verification run on synthetic 128-d dataset
uv run main.py --dataset synthetic --n 5000 --nq 200 --no-show

# Full SIFT1M filtered benchmark (auto-downloads SIFT1M if not cached)
uv run main.py --dataset sift1m

# Overlay ACORN C++ bench_fig7a.cpp CSV results in the interactive HTML chart
uv run main.py --dataset sift1m --acorn-csv C:/Lang/cpp/ACORN/fig7a_results.csv
```

### 3. Re-plot Existing Logs

```bash
uv run plot.py --dataset sift1m
uv run plot.py --dataset sift1m --acorn-csv C:/Lang/cpp/ACORN/fig7a_results.csv
```

## Directory Structure

```
examples/acorn/
├── main.py          # Filtered ANNS benchmark runner
├── module.py        # DEGFiltered and DEGPostfilter adapters
├── dataset.py       # SIFT1M / synthetic loading, metadata, cached filtered GT
├── presets.py       # Config YAML loader & grid generator
├── plot.py          # Interactive Plotly Recall@10 vs QPS chart (+ ACORN CSV overlay)
├── config.yml       # Benchmark sweep configuration
├── pyproject.toml   # Python project metadata
└── README.md
```
