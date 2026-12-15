# deglib: Python Bindings for the Dynamic Exploration Graph

Python bindings for the high-performance C++ Dynamic Exploration Graph (DEG) library, enabling approximate nearest neighbor search (ANNS) and graph exploration with state-of-the-art recall vs. QPS trade-offs.

---

## Table of Contents

- [Installation](#installation)
  - [From PyPI](#from-pypi)
  - [Build from Source](#build-from-source)
- [Quickstart & Examples](#quickstart--examples)
  - [Basic Usage](#basic-usage)
  - [Graph Types & Lifecycles](#graph-types--lifecycles)
  - [Saving and Loading Graphs](#saving-and-loading-graphs)
  - [Incremental / Streaming Graph Construction](#incremental--streaming-graph-construction)
  - [Filtered Search & Candidate Reranking](#filtered-search--candidate-reranking)
  - [Exploratory Search & Graph Navigation](#exploratory-search--graph-navigation)
  - [Graph Optimization, Quantization & Reranking Pipeline](#graph-optimization-quantization--reranking-pipeline)
- [Concepts & Parameters](#concepts--parameters)
  - [OptimizationTarget](#optimizationtarget)
  - [Unified Search Parameter `eps_or_ef`](#unified-search-parameter-eps_or_ef)
  - [Supported Metrics & Data Types](#supported-metrics--data-types)
- [Example Projects](#example-projects)
- [API Reference](#api-reference)
- [Development Setup](#development-setup)
---

## Installation

### From PyPI

```bash
pip install deglib
```

### Build from Source

To build and install the package directly from the repository:

```bash
cd python/
uv venv
uv pip install setuptools==83.0.0 nanobind==3.1.0 build==1.5.0 wheel==0.48.0
uv run python setup.py copy_build_files
uv pip install . --no-build-isolation
```

---

See [python/API.md](API.md) for the full API reference and [docs/python_metric_quantization_matrix.md](../docs/python_metric_quantization_matrix.md) for the complete metric/quantization behavior matrix.

## API Layers: High-Level vs. Low-Level

Top-level `deglib` intentionally exports only the **High-Level API** and core result/config types:
- `deglib.build`, `deglib.presort`, `deglib.compress`, `deglib.reranker`, `deglib.reranker_with_data`, `deglib.searcher`, `deglib.load_graph`
- `deglib.DynamicExplorationGraph`, `deglib.Searcher`, `deglib.Reranker`, `deglib.SearchResults`, `deglib.Metric`, `deglib.OptimizationTarget`

All **Low-Level / Expert APIs** live in submodules (`deglib.graph.create_empty`, `deglib.builder.GraphBuilder`, `deglib.optimization.prune_non_mrng_edges`, `deglib.transformation.make_*`, `deglib.search.RecallTable`, `deglib.cpu.InstructionSet`, `deglib.analysis.analyze_graph`, `deglib.tuning.predict_*`).

---

## Quickstart & Examples

### Basic Usage

```python
import numpy as np
import deglib

num_samples, dims = 10_000, 128

# 1. Create random feature dataset and query vector
data = np.random.random((num_samples, dims)).astype(np.float32)
query = np.random.random(dims).astype(np.float32)

# 2. Build index directly from data (metric="l2" by default)
graph = deglib.build(data)

# 3a. Query directly on the graph
res = graph.search(query, k=10, eps_or_ef=0.1)

# 3b. Or wrap in a Searcher for extra search optimizations (see python/API.md#deglibsearcher)
searcher = deglib.searcher(graph)
res = searcher.search(query, k=10, eps_or_ef=0.1)

print("Nearest neighbors:", res.indices)
print("Distance evals:", res.graph_distance_count, "| Hops:", res.graph_hop_count)
```

---

### Graph Types & Lifecycles

All search graphs are represented by `DynamicExplorationGraph`, backed by one of three internal graph engines:

1. **Fixed-Capacity Mutable (`SizeBoundedGraph`)**: Memory is preallocated for a fixed maximum capacity. Fast and memory-efficient for static/batch datasets.
   ```python
   graph = deglib.graph.create_empty(capacity=10_000, dim=128, edges_per_vertex=32, metric=deglib.Metric.FP32_L2)
   ```

2. **Chunk-Allocated Mutable (`DynamicGraph`)**: Dynamically allocates memory in chunks (e.g. 1024 vertices per chunk). Ideal for streaming datasets where total capacity is unknown.
   ```python
   graph = deglib.graph.create_dynamic_empty(dim=128, edges_per_vertex=32, metric=deglib.Metric.FP32_L2, chunk_size=1024)
   ```

3. **Read-Only Deployment (`ReadOnlyGraph`)**: Stripped of mutation structures for minimal memory footprint and maximum query throughput.
   ```python
   readonly_graph = graph.to_readonly()
   ```

---

### Saving and Loading Graphs

```python
# Save graph to disk (supports both mutable and read-only graphs)
graph.save_graph("index.deg")

# Load as compact, optimized read-only graph for production search
readonly_graph = deglib.load_graph("index.deg")

# Load as dynamic graph supporting further insertions and deletions
dynamic_graph = deglib.graph.load_dynamic_graph("index.deg")

# Load as fixed-capacity mutable graph
mutable_graph = deglib.graph.load_mutable_graph("index.deg")
```

---

### Incremental / Streaming Graph Construction

For continuous additions and removals, use `GraphBuilder`:

```python
import numpy as np
import deglib
from deglib.builder import GraphBuilder, OptimizationTarget
from deglib.distances import Metric

dims = 128
max_capacity = 10_000
edges_per_vertex = 32

# 1. Create empty mutable graph
graph = deglib.graph.create_empty(max_capacity, dims, edges_per_vertex, metric=Metric.FP32_L2)

# 2. Initialize builder
builder = GraphBuilder(graph, optimization_target=OptimizationTarget.StreamingData, seed=42)

# 3. Add entries (individually or in batches)
labels = np.arange(100, dtype=np.uint32)
features = np.random.random((100, dims)).astype(np.float32)
builder.add_entry(labels, features)

# 4. Remove entries by external label
builder.remove_entry(42)

# 5. Build / optimize
builder.build()
```

---

### Filtered Search & Candidate Reranking

```python
from deglib.search import Filter, rerank

# Search only within allowed external labels (supports Searcher.search, graph.search, and rerank)
allowed_ids = np.array([1, 5, 10, 42, 99], dtype=np.int32)
search_filter = Filter(allowed_ids, max_value=graph.size())

searcher = deglib.searcher(graph)
res = searcher.search(query, k=5, eps_or_ef=0.1, filter_labels=search_filter, return_distances=True)
indices, distances = res.indices, res.distances

# Exact distance reranking across candidates (also supports filter_labels=...)
queries = np.random.random((10, dims)).astype(np.float32)
candidates = np.random.randint(0, 1000, size=(10, 50), dtype=np.uint32)
base_vectors = np.random.random((1000, dims)).astype(np.float32)

top_indices, top_distances = rerank(
    metric=graph.get_metric(),
    queries=queries,
    candidate_indices=candidates,
    base_vectors=base_vectors,
    k_top=10,
    return_distances=True,
)
```

---

### Exploratory Search & Graph Navigation

DEG supports exploratory search directly from existing vertex labels (single or batch):

```python
# Explore graph starting from entry vertex label 105
exp_res = graph.explore(entry_external_label=105, k=10, eps_or_ef=0.1, include_entry=False)
explored_labels, distances = exp_res.indices, exp_res.distances

# Batch exploration from multiple entry vertices in parallel
batch_entries = np.array([105, 210, 315], dtype=np.uint32)
batch_exp = graph.explore(batch_entries, k=10, eps_or_ef=0.1, threads=4)
batch_labels, batch_distances = batch_exp.indices, batch_exp.distances

# Retrieve graph neighbors directly
neighbors = graph.get_neighbors(105)
batch_neighbors = graph.get_neighbors(batch_entries, threads=4)  # shape: (3, edges_per_vertex)
```

---

### Graph Optimization, Quantization & Reranking Pipeline

A complete end-to-end pipeline demonstrating **FLAS pre-sorting**, **multithreaded graph building**, **Int8 self-quantization**, **ReadOnlyGraph conversion**, and deployment with **`Searcher`** for automatic query quantization and high-precision reranking:

```python
import numpy as np
import deglib

num_vectors, dims = 10_000, 128
data = np.random.randn(num_vectors, dims).astype(np.float32)
query = np.random.randn(dims).astype(np.float32)

# 1. Build exploration graph in FP32
graph = deglib.build(data, metric="cosine")

# 2. Compress to 8-bit and auto-extract an FP16 reranker
searcher = deglib.searcher(graph, compress="8bit", reranker=True)

# 3. Fetch 1.5 * k candidates from graph and re-score with reranker
res = searcher.search(query, k=10, eps_or_ef=0.1, rerank_factor=1.5, return_distances=True)
print("Top-10 nearest neighbor indices:", res.indices)
print("Top-10 exact distances:", res.distances)
print("Graph dists:", res.graph_distance_count, "| Rerank dists:", res.rerank_distance_count)
```

---

## Concepts & Parameters

### Choosing `metric` (`"l2"`, `"cosine"`, `"normalized"`, `"ip"`)
- **`"l2"`** *(default)*: Euclidean distance — works on both unnormalized and normalized vectors.
- **`"cosine"`** *(unnormalized vectors)*: Direction/angle similarity — automatically normalizes database and query vectors.
- **`"normalized"`** *(already unit-norm vectors, `||x||_2 == 1`)*: Same similarity as `"cosine"`, without redundant normalization overhead.
- **`"ip"`** *(unnormalized vectors)*: Norm-sensitive Maximum Inner Product Search (MIPS).

### `OptimizationTarget`
Controls the topology optimization strategy:
- `OptimizationTarget.LowLID`: Default for datasets with low local intrinsic dimensionality (supports multithreaded building).
- `OptimizationTarget.HighLID`: Optimized for datasets with high local intrinsic dimensionality (supports multithreaded building).
- `OptimizationTarget.StreamingData`: Optimized for continuous dynamic additions and deletions.

### Unified Search Parameter: `eps_or_ef`
`Searcher` provides a unified exploration parameter `eps_or_ef`:
- **Relative Distance Margin (`eps_or_ef < 1.0`)**: Standard DEG dynamic distance exploration bound $(1 + \epsilon) \cdot d_{\text{cur}}$.
  - Small values (e.g. `eps_or_ef=0.001` or `0.01`): Faster query execution.
  - Higher values (e.g. `eps_or_ef=0.1` to `0.3`): Higher recall rate.
- **Fixed Candidate Pool (`eps_or_ef >= 1.0`)**: HNSW-style search with a fixed candidate pool size of `round(eps_or_ef)` during exploration.
  - Typical values: `64`, `96`, `128`, `200`, `400`.

```python
# Mode 1: Relative distance margin (default: eps_or_ef=0.1)
res = searcher.search(query, k=10, eps_or_ef=0.1, return_distances=True)

# Mode 2: Fixed candidate pool (HNSW-style)
res_ef = searcher.search(query, k=10, eps_or_ef=128, return_distances=True)

# Optional: hard per-query budget of graph distance computations (0 = unlimited)
indices = searcher.search(query, k=10, eps_or_ef=128, max_distance_computation_count=700).indices
```

### Supported Metrics & Data Types
- `Metric.FP32_L2`: Euclidean distance (`np.float32`)
- `Metric.FP32_InnerProduct`: Inner product / cosine distance (`np.float32`)
- `Metric.Uint8_L2`: 8-bit unsigned integer Euclidean distance (`np.uint8`)
- `Metric.Uint8_InnerProduct`: 8-bit unsigned integer inner product (`np.uint8`)
- `Metric.FP16_L2`: 16-bit half-precision Euclidean distance (`np.float16` / `np.uint16`)
- `Metric.FP16_InnerProduct`: 16-bit half-precision inner product (`np.float16` / `np.uint16`)
- `Metric.EVP_InnerProduct`: Quantized Equi-Voronoi Polytopes (EVP) bit-packed vectors (`np.uint8`)
- `Metric.Int8_InnerProduct`: 8-bit signed integer inner product (`np.int8`)
- `Metric.Int8_L2`: 8-bit signed integer Euclidean distance (`np.int8`)
- `Metric.Uint4_L2`: 4-bit unsigned integer Euclidean distance, packed 2 per byte (`np.uint8`)
- `Metric.Uint4_InnerProduct`: 4-bit unsigned integer inner product, packed 2 per byte (`np.uint8`)
- `Metric.Int4_L2`: 4-bit signed integer Euclidean distance, packed 2 per byte (`np.uint8`)
- `Metric.Int4_InnerProduct`: 4-bit signed integer inner product, packed 2 per byte (`np.uint8`)
- `Metric.UInt7_L2`: 7-bit unsigned integer Euclidean distance in [0, 127] (`np.int8`)
- `Metric.UInt7_InnerProduct`: 7-bit unsigned integer inner product in [0, 127] (`np.int8`)

---

## API Reference

For a complete overview of all Python modules, classes, and function signatures, see [API.md](API.md) or the [Official Documentation](https://dynamic-exploration-graph.readthedocs.io/).

---

## Example Projects

Ready-to-run example scripts with visual progress and evaluation are located in the [examples/](../examples/) directory:

- [examples/knng/](../examples/knng/): k-NN graph construction benchmark using EVP quantization and FP16 reranking (SISAP 2026 Challenge Task 1).
- [examples/mips/](../examples/mips/): Maximum Inner Product Search (MIPS) benchmark using $(d+1)$-dimensional $L_2$ transformation, FLAS pre-sorting, and SIMD FP16 inner products (SISAP 2026 Challenge Task 2).
- [examples/static_data/](../examples/static_data/): Static dataset indexing and ANNS benchmark.
- [examples/vibe/](../examples/vibe/): VIBE benchmark for modern embedding datasets with scalar quantization and interactive Plotly visualizations.
- [examples/dynamic_data/](../examples/dynamic_data/): Dynamic streaming additions and deletions.
- [examples/sliding_window/](../examples/sliding_window/): Sliding window continuous update benchmark against CleANN.


---

## Development Setup

If you want to contribute, modify C++ bindings, run tests, or build release packages:

```bash
# 1. Setup virtual environment and dependencies (using uv)
cd python/
uv venv
uv pip install setuptools==83.0.0 nanobind==3.1.0 build==1.5.0 wheel==0.48.0
uv run python setup.py copy_build_files

# 2. Install in editable mode
uv pip install -e . --no-build-isolation --verbose

# 3. Run test suite
uv run pytest

# 4. Format code
uv run ruff format .

# 5. Build distribution packages (sdist and binary wheels)
uv run python -m build
```