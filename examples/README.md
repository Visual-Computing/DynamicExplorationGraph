# DEG Examples

Standalone Python projects demonstrating `deglib` workflows and reproducing paper/challenge benchmarks. Each folder is an independent [`uv`](https://docs.astral.sh/uv/) project with its own `pyproject.toml` and README.

## Projects

- [`graph_2d`](./graph_2d/): Interactive 2D explorer — builds a DEG on a synthetic point cloud, traces search traversals, and compares against Delaunay, RNG, and MRNG graphs.
- [`static_data`](./static_data/): Static ANNS benchmark (Recall vs. QPS) on `sift1m`, `deep1m`, `glove-100`, `audio`, and `enron`.
- [`dynamic_data`](./dynamic_data/): Dynamic streaming benchmark (`AddHalf`, `AddHalfRemoveAndAddOneAtATime`, `AddAllRemoveHalf`).
- [`sliding_window`](./sliding_window/): Sliding-window continuous update benchmark reproducing the CleANN comparison.
- [`acorn`](./acorn/): Filtered ANNS benchmark reproducing ACORN Fig 7a with `deglib.search.Filter`.
- [`vibe`](./vibe/): VIBE top-100 ANNS benchmark on modern embedding datasets with quantization and interactive plots.
- [`knng`](./knng/): k-NN graph construction benchmark using EVP quantization and FP16 reranking (SISAP 2026 Challenge Task 1).
- [`mips`](./mips/): Maximum Inner Product Search benchmark using MIPS-to-L2 transform, FLAS pre-sorting, and FP16 inner products (SISAP 2026 Challenge Task 2).

> [!NOTE]
> Paper throughput numbers were measured using the native C++ benchmarks in [`cpp/bench/`](../cpp/bench/). Python runs include a small binding overhead.

## Running an Example

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it yet, then run any project directly — `uv` creates an isolated environment, builds the local `deglib` extension, and installs dependencies automatically:

```bash
cd examples/graph_2d
uv sync
uv run main.py
```

If you modified the C++ library or `nanobind` bindings, force a rebuild of `deglib`:

```bash
uv sync --reinstall-package deglib
```
