import time
from pathlib import Path

import deglib
import numpy as np


def _metric_tag(metric: str) -> str:
    return "FP32_L2" if metric.lower().strip() in ("euclidean", "l2") else "FP32_InnerProduct"


def _resolve_graph_cache_path(
    deg_dir: Path,
    n_vectors: int,
    dims: int,
    metric: str,
    k: int,
    opt_target: str,
    extend_k: int | None = None,
    extend_eps: float = 0.1,
) -> Path:
    """Resolves cached graph path under `<dataset_dir>/deg`."""
    ext_k = extend_k if extend_k is not None else k * 2
    m_tag = _metric_tag(metric)
    n_tag = "" if n_vectors >= 900_000 else f"N{n_vectors}_"
    preferred = deg_dir / f"{n_tag}{dims}D_{m_tag}_K{k}_AddK{ext_k}Eps{extend_eps:.1f}_{opt_target}.deg"
    if preferred.exists():
        return preferred

    alt = deg_dir / f"{n_tag}{dims}D_{m_tag}_K{k}_{opt_target}.deg"
    if alt.exists():
        return alt

    matches = list(deg_dir.glob(f"{n_tag}{dims}D_{m_tag}_K{k}_AddK*_{opt_target}.deg"))
    return matches[0] if matches else preferred


def _load_or_build_base_graph(
    X: np.ndarray,
    metric: str,
    k: int,
    opt_target: str,
    threads: int,
    dataset_dir: Path,
) -> deglib.DynamicExplorationGraph:
    """Builds or loads the cached DEG graph for the dataset (without presorting)."""
    n_vectors, dims = X.shape
    deg_dir = dataset_dir / "deg"
    deg_dir.mkdir(parents=True, exist_ok=True)

    cache_file = _resolve_graph_cache_path(deg_dir, n_vectors, dims, metric, k, opt_target)
    if cache_file.exists():
        graph = deglib.load_graph(str(cache_file))
        if graph.size() == n_vectors:
            print(f"Loading cached DEG graph from {cache_file}...", flush=True)
            return graph
        print(f"Cached graph {cache_file} has {graph.size()} nodes (expected {n_vectors}); rebuilding...", flush=True)

    threads_str = f", threads={threads}" if threads > 0 else ""
    print(f"Building DEG graph (Metric={metric}, K={k}, Opt={opt_target}, presort=False{threads_str})...", flush=True)
    graph = deglib.build(
        X,
        presort=False,
        edges_per_vertex=k,
        metric=metric,
        optimization_target=opt_target,
        optimize=False,
        threads=threads,
        show_progress=True,
    )
    print(f"Saving graph to cache {cache_file}...", flush=True)
    graph.save_graph(str(cache_file))
    return graph


class _BaseFilteredDEG:
    """Shared base for filtered DEG benchmark adapters."""

    def __init__(self, metric: str = "euclidean", k: int = 32, opt_target: str = "LowLID", threads: int = 0):
        self.metric = metric
        self.k = int(k)
        self.opt_target = opt_target
        self.threads = int(threads)
        self.eps_or_ef = 0.1
        self.graph: deglib.DynamicExplorationGraph | None = None
        self.searcher: deglib.Searcher | None = None

    @property
    def _search_param_str(self) -> str:
        return f"ef={int(round(self.eps_or_ef))}" if self.eps_or_ef >= 1.0 else f"eps={self.eps_or_ef}"

    def set_query_arguments(self, eps_or_ef: float) -> None:
        self.eps_or_ef = float(eps_or_ef)


class DEGFiltered(_BaseFilteredDEG):
    """Native bitset-filtered DEG search (`searcher.search(..., filter_labels=...)`)."""

    def __init__(self, metric: str = "euclidean", k: int = 32, opt_target: str = "LowLID", threads: int = 0):
        super().__init__(metric=metric, k=k, opt_target=opt_target, threads=threads)
        self.filters: dict[int, deglib.search.Filter] = {}

    def fit(self, X: np.ndarray, base_meta: np.ndarray, gamma: int, dataset_dir: Path) -> float:
        t0 = time.perf_counter()
        self.graph = _load_or_build_base_graph(X, self.metric, self.k, self.opt_target, self.threads, dataset_dir)
        t_opt = time.perf_counter()
        self.searcher = deglib.searcher(self.graph, optimize=True, threads=self.threads)
        print(f"Optimized searcher routing & prefetch in {time.perf_counter() - t_opt:.2f}s", flush=True)

        t_flt = time.perf_counter()
        n_base = len(X)
        self.filters.clear()
        is_mask_matrix = base_meta.ndim == 2
        attr_values = range(gamma) if is_mask_matrix else range(1, gamma + 1)
        for attr in attr_values:
            valid_ids = (
                np.flatnonzero(base_meta[attr])
                if is_mask_matrix
                else np.flatnonzero(base_meta == attr)
            ).astype(np.int32)
            self.filters[attr] = deglib.search.Filter(valid_ids, max_value=n_base)
        print(f"Precomputed {len(self.filters)} bitset Filter(s) in {time.perf_counter() - t_flt:.3f}s", flush=True)
        return time.perf_counter() - t0

    def query(self, v: np.ndarray, n: int, attr: int) -> np.ndarray:
        return self.searcher.search(
            v,
            k=n,
            eps_or_ef=self.eps_or_ef,
            filter_labels=self.filters[attr],
            threads=1,
            return_distances=False,
            unsorted=True,
        ).indices

    def __str__(self) -> str:
        return f"DEG-Filtered(k={self.k}, opt={self.opt_target}, {self._search_param_str})"


class DEGPostfilter(_BaseFilteredDEG):
    """Over-searches `k * gamma` candidates on DEG and post-filters by attribute (analogous to HNSW Postfilter)."""

    def __init__(self, metric: str = "euclidean", k: int = 32, opt_target: str = "LowLID", threads: int = 0):
        super().__init__(metric=metric, k=k, opt_target=opt_target, threads=threads)
        self.base_meta: np.ndarray | None = None
        self.gamma = 12

    def fit(self, X: np.ndarray, base_meta: np.ndarray, gamma: int, dataset_dir: Path) -> float:
        t0 = time.perf_counter()
        self.graph = _load_or_build_base_graph(X, self.metric, self.k, self.opt_target, self.threads, dataset_dir)
        t_opt = time.perf_counter()
        self.searcher = deglib.searcher(self.graph, optimize=True, threads=self.threads)
        print(f"Optimized searcher routing & prefetch in {time.perf_counter() - t_opt:.2f}s", flush=True)
        self.base_meta = base_meta
        self.gamma = int(gamma)
        return time.perf_counter() - t0

    def query(self, v: np.ndarray, n: int, attr: int) -> np.ndarray:
        over_factor = 18 if self.base_meta.ndim == 2 else self.gamma
        k_over = n * over_factor
        cands = self.searcher.search(
            v,
            k=k_over,
            eps_or_ef=self.eps_or_ef,
            threads=1,
            return_distances=False,
            unsorted=False,
        ).indices
        if self.base_meta.ndim == 2:
            mask = self.base_meta[attr, cands] != 0
        else:
            mask = self.base_meta[cands] == attr
        return cands[mask][:n]

    def __str__(self) -> str:
        return f"DEG-Postfilter(k={self.k}, opt={self.opt_target}, {self._search_param_str})"
