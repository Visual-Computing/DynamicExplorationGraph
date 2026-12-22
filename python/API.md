# `deglib` Python API Reference

Compact, complete reference for `deglib` (high-level top-level API + all 9 submodules).
See also: [Metric & Quantization Matrix](../docs/python_metric_quantization_matrix.md) · [Sphinx Docs](https://dynamic-exploration-graph.readthedocs.io/)

## Outline

| Section | Namespace | Symbols |
| :--- | :--- | :--- |
| [1. High-Level API](#1-high-level-api-deglib) | `deglib` | `build`, `presort`, `compress`, `reranker`, `reranker_with_data`, `searcher`, `load_graph` |
| [2. Metrics & CPU](#2-metrics--cpu-deglibdistances-deglibcpu) | `deglib.distances`, `deglib.cpu` | `Metric`, `floats_to_fp16`, `fp16_to_floats`, `InstructionSet`, `has_avx2`, `has_avx2_vnni`, `has_avx512`, `has_avx512_vnni`, `has_avx512_fp16`, `has_fp16` |
| [3. Graphs](#3-graphs-deglibgraph) | `deglib.graph` | `DynamicExplorationGraph`, `create_empty`, `create_dynamic_empty`, `create_random_graph`, `load_readonly_graph`, `load_mutable_graph`, `load_dynamic_graph`, `compress`, `get_num_useful_threads` |
| [4. Incremental Builder](#4-incremental-builder-deglibbuilder) | `deglib.builder` | `OptimizationTarget`, `GraphBuilder`, `BuilderStatus`, `ProgressCallback` |
| [5. Search & Reranking](#5-search--reranking-deglibsearch) | `deglib.search` | `SearchResults`, `Searcher`, `Reranker`, `rerank`, `Filter`, `RecallTable`, `ParetoLine` |
| [6. Transformations](#6-transformations--quantization-deglibtransformation) | `deglib.transformation` | `FeatureTransformation`, `TransformationType`, `make_mips_transform`, `make_l2_normalize_transform`, `make_fast_hadamard_rotation`, `make_quantizer_pipeline`, `make_evp_quantizer`, `make_scalar_quantizer_*`, `apply_on_database`, `apply_on_query` |
| [7. Optimization](#7-optimization--pruning-degliboptimization) | `deglib.optimization` | `presort`, `prune_non_mrng_edges`, `prune_worst_edges` |
| [8. Analysis](#8-graph-analysis-deglibanalysis) | `deglib.analysis` | `GraphStats`, `analyze_graph`, `calc_graph_quality`, `calc_avg_edge_weight`, `calc_edge_weight_histogram`, `check_graph_weights`, `check_graph_regularity`, `check_graph_connectivity`, `calc_non_mrng_edges`, `calc_search_reachability`, `calc_exploration_reach` |
| [9. Tuning](#9-pre-build-tuning-deglibtuning) | `deglib.tuning` | `DatasetProfile`, `TargetPrediction`, `QuantizationPrediction`, `measure_dataset_profile`, `predict_optimization_target`, `predict_quantization`, `predict_quantization_normalized` |

Top-level `deglib` also re-exports `DynamicExplorationGraph`, `Searcher`, `Reranker`, `SearchResults`, `Metric`, and `OptimizationTarget`.

---

## 1. High-Level API (`deglib`)

```python
deglib.build(
    data: np.ndarray,
    labels: Iterable[int] | np.ndarray | None = None,
    metric: Literal["l2", "euclidean", "cosine", "normalized", "ip"] | Metric | str = "l2",
    compress: Literal["32bit", "16bit", "8bit", "4bit", "2bit", "auto"] | Metric | str | None = None,
    edges_per_vertex: int = 32,
    optimization_target: OptimizationTarget | str = OptimizationTarget.Auto,
    extend_k: int = 0,
    extend_eps: float = 0.1,
    improve_k: int = 0,
    improve_eps: float = 0.001,
    max_path_length: int = 5,
    improve_tries: int = 0,
    seed: int = 7,
    presort: bool | np.ndarray | None = None,
    optimize: bool = True,
    threads: int = 0,
    show_progress: bool | None = None,
) -> DynamicExplorationGraph

deglib.presort(
    vectors: np.ndarray,
    metric: Metric | str = Metric.FP32_L2,
    radius_decay: float = 0.9,
    threads: int = 0,
    callback: Callable[[float], bool | None] | None = None,
    show_progress: bool = False,
) -> np.ndarray

deglib.compress(
    graph: DynamicExplorationGraph,
    target: Literal["32bit", "16bit", "8bit", "4bit", "2bit", "auto"] | Metric | str,
    threads: int = 0,
) -> DynamicExplorationGraph

deglib.reranker(
    graph: DynamicExplorationGraph,
    compress: Literal["16bit", "8bit"] | Metric | str | None = "16bit",
    optimize: bool = True,
    threads: int = 0,
) -> Reranker

deglib.reranker_with_data(
    graph: DynamicExplorationGraph,
    data: np.ndarray,
    labels: Sequence[int] | np.ndarray | None = None,
    compress: Literal["16bit", "8bit"] | Metric | str | None = "16bit",
    metric: Literal["l2", "cosine", "normalized", "ip"] | Metric | str | None = None,
    optimize: bool = True,
    threads: int = 0,
) -> Reranker

deglib.searcher(
    graph: DynamicExplorationGraph,
    compress: Literal["32bit", "16bit", "8bit", "4bit", "2bit", "auto"] | Metric | str | None = None,
    reranker: Reranker | bool | Metric | str | None = None,
    optimize: bool = True,
    threads: int = 0,
) -> Searcher

deglib.load_graph(path: Path | str) -> DynamicExplorationGraph  # alias for load_readonly_graph
```

- **`metric`**: `"l2"`/`"euclidean"` (Euclidean); `"cosine"` (attaches `L2NormalizeTransform` if unnormalized); `"normalized"` (already unit-norm, skips normalization); `"ip"`/`"mips"` (lifts unnormalized vectors into `MipsTransform(d+1)+L2` for build, swaps back to `d`-dim `InnerProduct`). Or pass an explicit `Metric`.
- **`compress`**: `"32bit"`/`"fp32"`, `"16bit"`/`"fp16"`, `"8bit"`/`"auto"` (`Uint7_L2` on L2, `predict_quantization` on cosine/normalized, `Int8_InnerProduct` on unnormalized IP), `"4bit"` (`Uint4_L2` or `Int4_InnerProduct`), `"2bit"`/`"evp"` (`EVP_InnerProduct`), or explicit `Metric`.
- **`presort`**: `None` auto-enables FLAS 1D pre-sorting for `float32`/`float16`; `bool` forces/disables; 1D `uint32` array applies precomputed indices.
- **`reranker`** (on `searcher`): `True` auto-extracts `"16bit"` from uncompressed `graph`; `str`/`Metric` extracts at that precision; `Reranker` uses prebuilt instance (zero-copy when `graph` is already `ReadOnlyGraph` and `compress=None`).
- **`threads`**: `0` uses all CPU cores.

---

## 2. Metrics & CPU (`deglib.distances`, `deglib.cpu`)

### `Metric` (`IntEnum`)

| Precision | Members | NumPy Dtype | Notes |
| :--- | :--- | :--- | :--- |
| FP32 | `FP32_L2`, `FP32_InnerProduct` | `np.float32` | Exact float32 |
| FP16 | `FP16_L2`, `FP16_InnerProduct` | `np.float16` / `np.uint16` | IEEE-754 half |
| INT8 | `Int8_InnerProduct` | `np.int8` | Signed 8-bit |
| UINT8 | `Uint8_L2`, `Uint8_InnerProduct`, `Uint8_L1` | `np.uint8` | Unsigned 8-bit |
| UINT7 | `Uint7_L2`, `Uint7_InnerProduct` | `np.int8` | Values in `[0, 127]` |
| INT4 | `Int4_InnerProduct` | `np.uint8` | Packed 2/byte |
| UINT4 | `Uint4_L2`, `Uint4_InnerProduct`, `Uint4_L1` | `np.uint8` | Packed 2/byte |
| EVP | `EVP_InnerProduct` | `np.uint8` | Ternary bitmasks, `2 * ((dim + 7) // 8)` bytes |

```python
Metric.resolve(metric: Metric | str | int, distance_kind: str | None = None, instruction: InstructionSet | str | None = None) -> Metric
metric.with_instruction(instruction: InstructionSet | str) -> Metric
metric.get_instruction(dim: int = 16) -> InstructionSet
metric.get_dtype() -> np.dtype
metric.get_accepted_dtypes() -> tuple[np.dtype, ...]
metric.get_data_size(dim: int) -> int
metric.get_query_data_size(dim: int) -> int
metric.compute_distance(vec1: np.ndarray, vec2: np.ndarray) -> float
metric.compute_distances(query: np.ndarray, targets: np.ndarray, threads: int = 0) -> np.ndarray

floats_to_fp16(floats: np.ndarray) -> np.ndarray
fp16_to_floats(fp16_vals: np.ndarray) -> np.ndarray
```

### `InstructionSet` (`IntEnum`) & CPU Detection

Members: `Auto`, `Scalar`, `AVX2`, `AVX2_VNNI`, `AVX512`, `AVX512_VNNI`.

```python
InstructionSet.resolve(instruction: InstructionSet | str | int) -> InstructionSet
has_avx2() -> bool
has_avx2_vnni() -> bool
has_avx512() -> bool
has_avx512_vnni() -> bool
has_avx512_fp16() -> bool
has_fp16() -> bool
```

---

## 3. Graphs (`deglib.graph`)

### Factories, Loaders & Helpers

```python
create_empty(capacity: int, dim: int, edges_per_vertex: int = 32, metric: Metric | str = Metric.FP32_L2, transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None) -> DynamicExplorationGraph
create_dynamic_empty(dim: int, edges_per_vertex: int = 32, metric: Metric | str = Metric.FP32_L2, chunk_size: int = 1024, transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None) -> DynamicExplorationGraph
create_random_graph(features: np.ndarray, edges_per_vertex: int = 32, metric: Metric | str = Metric.FP32_L2, seed: int = 7, optimize: bool = True, transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None) -> DynamicExplorationGraph
load_readonly_graph(path: Path | str) -> DynamicExplorationGraph
load_mutable_graph(path: Path | str, capacity: int = 0) -> DynamicExplorationGraph
load_dynamic_graph(path: Path | str, chunk_size: int = 1024) -> DynamicExplorationGraph
compress(graph: DynamicExplorationGraph, target: str | Metric, threads: int = 0) -> DynamicExplorationGraph
get_num_useful_threads(requested: int, max_limit: int) -> int
```

### `DynamicExplorationGraph`

```python
# Introspection & I/O
graph.size() -> int
graph.get_dim() -> int
graph.get_metric() -> Metric
graph.get_instruction() -> InstructionSet
graph.get_data_size() -> int
graph.get_edges_per_vertex() -> int
graph.is_mutable() -> bool
graph.has_vertex(external_label: int) -> bool
graph.get_labels() -> np.ndarray                       # uint32 ordered by internal slot
graph.get_neighbors(external_label: int | np.ndarray | Sequence[int], threads: int = 1) -> list[int] | np.ndarray
graph.get_po() -> int; graph.get_pl() -> int; graph.get_nl() -> int
graph.has_transformations() -> bool
graph.get_transformations() -> list[FeatureTransformation]
graph.get_entry_vertex_indices() -> list[int]
graph.set_entry_vertex_indices(indices: Sequence[int] | np.ndarray) -> None
graph.optimize(sample_count: int = 300, median_subset: int = 4096) -> None
graph.save_graph(path: Path | str) -> None

# Search, Explore & Reachability
graph.search(query: np.ndarray, eps_or_ef: float = 0.0, k: int = 10, filter_labels: Any = None, max_distance_computation_count: int = 0, threads: int = 0, return_distances: bool = True, unsorted: bool = False) -> SearchResults
graph.explore(entry_external_label: int | np.ndarray | Sequence[int], k: int, max_distance_computation_count: int = 0, eps_or_ef: float = 0.0, include_entry: bool = True, threads: int = 1, filter_labels: Any = None, return_distances: bool = True, unsorted: bool = False) -> SearchResults
graph.has_path(from_external_labels: int | np.ndarray | Sequence[int], to_external_label: int, eps: float = 0.0, k: int = 1, return_distances: bool = True) -> tuple[np.ndarray, np.ndarray] | np.ndarray

# Calibration
graph.to_recall_table(k: int, mode: Literal["ef", "eps"], sample_count: int = 300, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, threads: int = 0) -> RecallTable
graph.to_recall_tables(k: int, sample_count: int = 300, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, threads: int = 0) -> list[RecallTable]
graph.to_pareto_line(k: int | None = None, recall_tables: RecallTable | Sequence[RecallTable] | None = None, sample_count: int | None = None, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, threads: int = 0, rounds: int = 3) -> ParetoLine

# Conversion
graph.to_readonly() -> DynamicExplorationGraph
graph.to_mutable(max_size: int = 0, threads: int = 0) -> DynamicExplorationGraph
graph.to_dynamic(chunk_size: int = 1024, threads: int = 0) -> DynamicExplorationGraph
graph.with_metric(metric: Metric | str, threads: int = 0) -> DynamicExplorationGraph
graph.with_transformations(transformations: FeatureTransformation | Sequence[FeatureTransformation], metric: Metric | str | None = None, threads: int = 0) -> DynamicExplorationGraph
graph.with_features(features: np.ndarray, metric: Metric | str | None = None, order: Literal["label", "internal"] = "label", transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None, threads: int = 0) -> DynamicExplorationGraph
graph.to_reranker(metric: Metric | str, transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None, optimize: bool = True, threads: int = 0) -> Reranker
graph.to_searcher(metric: Metric | str | None = None, reranker: Reranker | None = None, normalize_query: bool = False, optimize: bool = True, threads: int = 0) -> Searcher
graph.reorder(order: Sequence[int] | np.ndarray) -> DynamicExplorationGraph
```

---

## 4. Incremental Builder (`deglib.builder`)

- **`OptimizationTarget` (`IntEnum`)**: `Auto`, `StreamingData` (single-threaded, shifting streams), `HighLID` (parallel, LID > 15), `LowLID` (default parallel, LID ≤ 15). Has `OptimizationTarget.resolve(target)`.
- **`BuilderStatus`**: `step`, `added`, `deleted`, `improved`, `tries`, `step_added_ids`, `step_deleted_ids`, `total_added_ids`, `total_deleted_ids`.
- **`ProgressCallback(num_new_entries, num_remove_entries, bar_length=60, min_print_interval=0.1)`**.

```python
GraphBuilder(
    graph: DynamicExplorationGraph,
    seed: int = 7,
    optimization_target: OptimizationTarget | str = OptimizationTarget.LowLID,
    extend_k: int = 0,
    extend_eps: float = 0.1,
    improve_k: int = 0,
    improve_eps: float = 0.001,
    max_path_length: int = 5,
    improve_tries: int = 0,
    threads: int = 0,
)
builder.add_entry(external_label: int | Iterable[int] | np.ndarray, feature: np.ndarray) -> None
builder.remove_entry(external_label: int | Iterable[int] | np.ndarray) -> None
builder.get_num_new_entries() -> int
builder.get_num_remove_entries() -> int
builder.set_threads(threads: int) -> None
builder.set_batch_size(tasks_per_batch: int, task_size: int) -> None
builder.get_batch_size() -> int
builder.build(callback: Callable[[BuilderStatus], None] | None = None, show_progress: bool = False, infinite: bool = False) -> BuilderStatus
builder.stop() -> None
```

---

## 5. Search & Reranking (`deglib.search`)

### `SearchResults`

Zero-copy NumPy views: `indices` (`uint32`: `(found,)` single or `(N, k)` batch padded with `UINT32_MAX`), `distances` (`float32` or `None`, batch padded with `NaN`), `graph_distance_count`, `rerank_distance_count`, `graph_hop_count`, `__len__()`.

### `Searcher`

```python
Searcher(graph: DynamicExplorationGraph, reranker: Reranker | None = None, normalize_query: bool = False, optimize: bool = False, threads: int = 0)
searcher.graph -> DynamicExplorationGraph
searcher.normalize_query -> bool  # get/set
searcher.optimize(n_clusters: int = 128, n_iter: int = 3, sample_size: int = 0, threads: int = 0, use_routing: bool = True) -> None
searcher.search(query: np.ndarray, k: int = 10, eps_or_ef: float = 0.1, rerank_factor: float = 1.0, threads: int = 1, return_distances: bool = False, unsorted: bool = False, max_distance_computation_count: int = 0, filter_labels: Filter | np.ndarray | Sequence[int] | None = None) -> SearchResults
searcher.to_recall_table(k: int, mode: Literal["ef", "eps"], rerank_factor: float = 1.0, sample_count: int = 300, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, threads: int = 0) -> RecallTable
searcher.to_recall_tables(k: int, sample_count: int = 300, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, rerank_factors: Sequence[float] | np.ndarray | None = None, threads: int = 0) -> list[RecallTable]
searcher.to_pareto_line(k: int | None = None, recall_tables: RecallTable | Sequence[RecallTable] | None = None, sample_count: int | None = None, recall_range: tuple[float, float] | None = None, recall_step: float | None = None, target_recalls: Sequence[float] | np.ndarray | None = None, rerank_factors: Sequence[float] | np.ndarray | None = None, threads: int = 0, rounds: int = 3) -> ParetoLine
```

- **`eps_or_ef`**: `< 1.0` (`eps`) stops relative to the current k-th best distance; `>= 1.0` (`ef`) keeps the `ef` best candidates in the search queue.

### `Filter`, `RecallTable`, `ParetoLine`, `Reranker`, `rerank`

```python
Filter(valid_labels: np.ndarray, max_value: int = -1, max_label_count: int = -1)
Filter.create_filter(valid_labels: Filter | np.ndarray | Sequence[int], max_value: int = -1) -> Filter

# RecallTable properties/methods: k, sample_count, is_ef, is_eps, rerank_factor, recall_bounds, entries, eps_or_ef_values(), param_for(target_recall, clamp=False), __len__(), __str__()
# ParetoLine properties/methods:  k, sample_count, recall_bounds, recall_tables, entries, eps_or_ef_values(), params(), param_for(target_recall, clamp=False), __len__(), __str__()

Reranker(metric: Metric | str, base_vectors: np.ndarray, transformations: FeatureTransformation | Sequence[FeatureTransformation] | None = None, optimize: bool = False, threads: int = 0, row_indices: np.ndarray | None = None)
reranker.get_num_base_vectors() -> int
reranker.get_instruction() -> InstructionSet
reranker.get_po() -> int; reranker.get_pl() -> int
reranker.optimize(sample_count: int = 300, num_candidates: int = 150) -> None
reranker.rerank(queries: np.ndarray, candidate_indices: np.ndarray, k_top: int = 0, threads: int = 0, return_distances: bool = False, unsorted: bool = False, filter_labels: Filter | np.ndarray | Sequence[int] | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]

deglib.search.rerank(metric: Metric | str, queries: np.ndarray, candidate_indices: np.ndarray, base_vectors: np.ndarray | None = None, k_top: int = 0, threads: int = 0, return_distances: bool = False, unsorted: bool = False, filter_labels: Filter | np.ndarray | Sequence[int] | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]
```

---

## 6. Transformations & Quantization (`deglib.transformation`)

- **`FeatureTransformation`**: properties `name`, `type` (`TransformationType`: `Spatial`, `Rotation`, `Quantizer`), `input_dim`, `output_dim`, `output_dtype`, `output_byte_size`, `is_fitted`; methods `transform_database(vectors, threads=0)`, `transform_query(queries)`, `serialize()`.

```python
make_mips_transform(vectors: np.ndarray, max_norm: float = 0.0, scale: bool = True) -> FeatureTransformation
make_l2_normalize_transform(vectors_or_dim: np.ndarray | int) -> FeatureTransformation
make_fast_hadamard_rotation(vectors: np.ndarray, seed: int = 7, rounds: int = 0, auto_detect: bool = True) -> FeatureTransformation
make_quantizer_pipeline(vectors: np.ndarray, quant: Metric | str, quantile: float = -1.0, use_rerank: bool = False, threads: int = 0, seed: int = 7) -> list[FeatureTransformation]
make_evp_quantizer(vectors: np.ndarray, non_zeros: int = 0, threads: int = 0) -> FeatureTransformation
make_scalar_quantizer_int8(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation
make_scalar_quantizer_uint8(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation
make_scalar_quantizer_uint7(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation
make_scalar_quantizer_uint4(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation
make_scalar_quantizer_int4(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation
make_scalar_quantizer_fp16(vectors: np.ndarray, quantile: float = -1.0) -> FeatureTransformation

apply_on_database(transformations: FeatureTransformation | Sequence[FeatureTransformation], vectors: np.ndarray, threads: int = 0) -> np.ndarray
apply_on_query(transformations: FeatureTransformation | Sequence[FeatureTransformation], queries: np.ndarray) -> np.ndarray
```

---

## 7. Optimization & Pruning (`deglib.optimization`)

```python
presort(vectors: np.ndarray, metric: Metric | str = Metric.FP32_L2, radius_decay: float = 0.9, threads: int = 0, callback: Callable[[float], bool | None] | None = None, show_progress: bool = False) -> np.ndarray
prune_non_mrng_edges(graph: DynamicExplorationGraph, threads: int = 0) -> int
prune_worst_edges(graph: DynamicExplorationGraph, prune_worst: int, threads: int = 0) -> None
```

---

## 8. Graph Analysis (`deglib.analysis`)

- **`GraphStats`**: summary object returned by `analyze_graph` (attribute & dict-like access, `.keys()`, `.to_dict()`, `str(stats)`).

```python
analyze_graph(graph: Any, base_top: Any | None = None, sample_size: int = 0, threads: int = 0, print_stats: bool = True) -> GraphStats
calc_graph_quality(graph: Any, base_top: Any, sample_size: int = 0, threads: int = 0) -> float
calc_avg_edge_weight(graph: Any, scale: int = 1) -> float
calc_edge_weight_histogram(graph: Any, sort: bool, scale: int = 1) -> list[float]
check_graph_weights(graph: Any) -> bool
check_graph_regularity(graph: Any, expected_vertices: int, check_back_link: bool = False) -> bool
check_graph_connectivity(graph: Any) -> bool
calc_non_mrng_edges(graph: Any) -> int
calc_search_reachability(graph: Any) -> float
calc_exploration_reach(graph: Any) -> float
```

---

## 9. Pre-Build Tuning (`deglib.tuning`)

Base-only geometric profiling and prediction from `float32`/`float16` vectors (no queries or ground truth needed).

```python
@dataclass(frozen=True) class DatasetProfile:        sample_count, dim, participation_ratio, rel_contrast_1, pp_iqr, d16_skew, ball_cnt_p90_p10_r15, hadamard_kurt, metric
@dataclass(frozen=True) class TargetPrediction:      target: OptimizationTarget, lowlid_advantage_pct: float, profile: DatasetProfile
@dataclass(frozen=True) class QuantizationPrediction: metric: Metric, uint7_advantage_pct: float, profile: DatasetProfile

measure_dataset_profile(data: np.ndarray, metric: Metric | str | int = Metric.FP32_L2, sample_count: int = 16000, query_count: int = 0, seed: int = 7, threads: int = 0) -> DatasetProfile
predict_optimization_target(data_or_profile: np.ndarray | DatasetProfile, metric: Metric | str | int = Metric.FP32_L2, sample_count: int = 16000, query_count: int = 0, seed: int = 7, threads: int = 0) -> TargetPrediction
predict_quantization(data_or_graph: np.ndarray | DynamicExplorationGraph, metric: Metric | str | int = Metric.FP32_L2, sample_count: int = 16000, query_count: int = 0, seed: int = 7, threads: int = 0) -> QuantizationPrediction
predict_quantization_normalized(data: np.ndarray, is_cosine: bool, metric: Metric | str | int = Metric.FP32_InnerProduct, sample_count: int = 16000, seed: int = 7, threads: int = 0) -> QuantizationPrediction
```
