# deglib: Dynamic Exploration Graph for Python

Approximate nearest neighbor search (ANNS), dynamic index updates, and exploratory graph search — backed by C++20 with AVX2/AVX-512 SIMD kernels via `nanobind`.

---

## Installation

```bash
pip install deglib
```

Requires Python 3.10+ (`numpy`, `psutil`). For building from source, see [Development & Building from Source](#development--building-from-source).

---

## Quickstart

```python
import numpy as np
import deglib

data = np.random.randn(10_000, 128).astype(np.float32)
query = np.random.randn(128).astype(np.float32)

# 1. Build a search graph directly from data
graph = deglib.build(data, metric="l2")

# 2. Search top-10 nearest neighbors
res = graph.search(query, k=10, eps_or_ef=0.1)
print("IDs:", res.indices, "| Distances:", res.distances)

# 3. Batch search across multiple queries using all CPU cores
queries = np.random.randn(100, 128).astype(np.float32)
batch_res = graph.search(queries, k=10, eps_or_ef=0.1, threads=0)

# 4. Save and reload as a compact read-only graph
graph.save_graph("index.deg")
readonly_graph = deglib.load_graph("index.deg")
```

---

## Common Workflows

### Compressed Search with Reranking

Build in FP32, compress to 8-bit for fast graph traversal, and automatically extract an FP16 reranker to re-score the top candidates:

```python
graph = deglib.build(data, metric="cosine")

searcher = deglib.searcher(graph, compress="8bit", reranker=True)
res = searcher.search(
    query,
    k=10,
    eps_or_ef=0.1,
    rerank_factor=1.5,
    return_distances=True,
)
print("IDs:", res.indices, "| Distances:", res.distances)
```

For lower build RAM, compress directly during construction via `deglib.build(data, metric="l2", compress="8bit")`.

### Filtered Search & Graph Exploration

```python
from deglib.search import Filter

# Restrict results to a subset of external labels
allowed_ids = np.array([1, 5, 10, 42, 99], dtype=np.int32)
search_filter = Filter(allowed_ids, max_value=graph.size())
res = searcher.search(query, k=5, eps_or_ef=0.1, filter_labels=search_filter, return_distances=True)

# Explore starting from an existing vertex ID (or a batch of IDs)
exp = graph.explore(entry_external_label=42, k=10, eps_or_ef=0.1, include_entry=False)
neighbors = graph.get_neighbors(42)
```

### Dynamic / Streaming Updates

Use `GraphBuilder` with a mutable graph (`create_dynamic_empty` or `create_empty`) to insert and delete vectors incrementally:

```python
from deglib.builder import GraphBuilder, OptimizationTarget

dyn_graph = deglib.graph.create_dynamic_empty(dim=128, edges_per_vertex=32, metric=deglib.Metric.FP32_L2)
builder = GraphBuilder(dyn_graph, optimization_target=OptimizationTarget.StreamingData, seed=42)

builder.add_entry(np.arange(100, dtype=np.uint32), np.random.randn(100, 128).astype(np.float32))
builder.remove_entry(42)
status = builder.build()
print(f"Added: {status.added}, Deleted: {status.deleted}")
```

---

## Key Parameters

### `metric`

| Value | When to use |
| :--- | :--- |
| `"l2"` *(default)* | Euclidean distance (normalized or unnormalized vectors) |
| `"cosine"` | Angle similarity on unnormalized vectors (auto-normalizes DB and queries) |
| `"normalized"` | Already L2-normalized vectors (`\|\|x\|\|_2 == 1`, skips normalization) |
| `"ip"` / `"mips"` | Norm-sensitive Maximum Inner Product Search |

For explicit quantized metrics (e.g. `Metric.Uint7_L2`, `Metric.Int8_InnerProduct`, `Metric.Uint4_L2`, `Metric.EVP_InnerProduct`), see the [API Reference](https://github.com/Visual-Computing/DynamicExplorationGraph/blob/main/python/API.md#2-metrics--cpu-deglibdistances-deglibcpu).

### `compress`

| Value | Behavior |
| :--- | :--- |
| `"32bit"` / `"16bit"` | Exact `FP32` or half-precision `FP16` |
| `"8bit"` / `"auto"` | Picks `Uint7_L2` vs. `Int8_InnerProduct` automatically (or `Uint7_L2` on L2) |
| `"4bit"` | Packed 4-bit (`Uint4_L2` or `Int4_InnerProduct`) |
| `"2bit"` / `"evp"` | Ternary bit-packed `EVP_InnerProduct` |

### `eps_or_ef`

Controls the speed vs. recall trade-off — higher values find more true neighbors but take longer:

- **`< 1.0` (`eps` mode, recommended default):** Stops searching once nearby neighbors aren't close enough to the current k-th best result (relative margin `eps`). Adapts automatically to the data. Start with `0.1`; lower (`0.0`–`0.05`) is faster, higher (`0.2`–`0.3`) gives higher recall.
- **`>= 1.0` (`ef` mode):** Always keeps the `ef` best candidates while searching. Gives more predictable latency per query (e.g. `64`, `128`, `200`).

### `OptimizationTarget`

All targets support adding and removing vertices; they differ in how new batches are inserted:

- `Auto` *(default in `deglib.build`)*: Selects `LowLID` vs. `StreamingData` from dataset geometry.
- `LowLID` / `HighLID`: Multi-threaded batch insertion (`LID <= 15` / `LID > 15`).
- `StreamingData`: Single-threaded insertion for unknown LID or shifting distributions.

---

## Further Reading

- **Compact API Reference:** [python/API.md](https://github.com/Visual-Computing/DynamicExplorationGraph/blob/main/python/API.md)
- **Full Documentation:** [dynamic-exploration-graph.readthedocs.io](https://dynamic-exploration-graph.readthedocs.io/)
- **Runnable Examples:** [examples/](https://github.com/Visual-Computing/DynamicExplorationGraph/tree/main/examples) (`acorn`, `graph_2d`, `knng`, `mips`, `static_data`, `vibe`, `dynamic_data`, `sliding_window`)

---

## Development & Building from Source

Requires [`uv`](https://docs.astral.sh/uv/) and a C++20 compiler:

```bash
cd python/
uv venv
uv pip install setuptools==83.0.0 nanobind==3.1.0 build==1.5.0 wheel==0.48.0
uv run python setup.py copy_build_files
uv pip install -e . --no-build-isolation
```

Common commands inside `python/`:

- **Run tests:** `uv run pytest`
- **Format code:** `uv run ruff format .`
- **Build wheel / sdist:** `uv run python -m build`
- **Rebuild after C++ changes:** `uv pip install -e . --no-build-isolation`
