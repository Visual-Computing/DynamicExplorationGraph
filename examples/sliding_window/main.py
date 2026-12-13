"""
====================================================================================================
DEG Sliding Window / Rolling Update Benchmark (CleANN-Compatible Protocol)
====================================================================================================

Executes the rolling-update (sliding-window) benchmark protocol from CleANN
(arXiv:2507.19802v1) using `deglib`:
  1. Build initial DEG graph on the first `window_size` vectors.
  2. Run `rounds` rolling-update batches (default 100), each deleting the oldest
     `batch_size` vectors (default 1% of window) and inserting `batch_size` new vectors.
  3. After each update batch, evaluate batch search over all queries at one or more
     `--search-eps` settings against cached exact Top-k ground truth.
  4. Report CleANN-compatible metrics (Build time, Total time, Recall@k Start/Mid/End/Mean,
     Search throughput in txn/ms, Update throughput in updates/ms), save JSON results,
     and generate a dual-panel comparison plot.
"""

import argparse
import json
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

import deglib
from dataset import (
    DATASET_METADATA,
    fbin_read,
    fvecs_read,
    get_default_cache_dir,
    get_or_create_rolling_update_ground_truth,
    load_benchmark_dataset,
    resolve_metric,
)


def compute_batch_recall(returned_labels: np.ndarray, gt_labels: np.ndarray) -> float:
    """Vectorized Recall@k over a batch of queries."""
    k = returned_labels.shape[1]
    matches = (returned_labels[:, :, None] == gt_labels[:, None, :k]).any(axis=2)
    return float(matches.sum()) / float(returned_labels.shape[0] * k)


def resolve_optimization_target(name: str) -> deglib.builder.OptimizationTarget:
    mapping = {
        "streamingdata": deglib.builder.OptimizationTarget.StreamingData,
        "streaming": deglib.builder.OptimizationTarget.StreamingData,
        "lowlid": deglib.builder.OptimizationTarget.LowLID,
        "highlid": deglib.builder.OptimizationTarget.HighLID,
        "auto": deglib.builder.OptimizationTarget.Auto,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unknown optimization target '{name}'. Choose from: StreamingData, LowLID, HighLID, Auto")
    return mapping[key]


def run_rolling_update_benchmark(
    base_vectors: np.ndarray,
    query_vectors: np.ndarray,
    dataset_short_name: str,
    metric: deglib.Metric,
    metric_name: str,
    window_size: int = 50_000,
    batch_size: int = 500,
    rounds: int = 100,
    edges_per_vertex: int = 32,
    search_k: int = 50,
    search_eps_list: list[float] | None = None,
    threads: int = 16,
    optimization_target: str = "StreamingData",
    extend_k: int | None = None,
    extend_eps: float = 0.1,
    improve_k: int | None = None,
    improve_eps: float = 0.001,
    improve_tries: int = 0,
    gt_data_prefix: Path | None = None,
    shuffled_data: bool = False,
    setting_name: str | None = None,
    results_dir: str = "results",
    no_show: bool = False,
    save_plot: str | None = None,
):
    if search_eps_list is None or len(search_eps_list) == 0:
        search_eps_list = [0.03]

    total_vectors = len(base_vectors)
    needed_vectors = window_size + (rounds * batch_size)
    if total_vectors < needed_vectors:
        raise ValueError(
            f"Dataset has {total_vectors:,} vectors, but {needed_vectors:,} are required "
            f"for window_size={window_size:,}, batch_size={batch_size:,}, rounds={rounds}."
        )

    dims = base_vectors.shape[1]
    eff_extend_k = extend_k if extend_k is not None else edges_per_vertex * 2
    eff_improve_k = improve_k if improve_k is not None else edges_per_vertex
    opt_target = resolve_optimization_target(optimization_target)

    print("=" * 80)
    print("  DEG Rolling Update / Sliding Window Benchmark (CleANN Protocol)")
    print("=" * 80)
    print(f"  Dataset:            {dataset_short_name} ({dims}D, {len(query_vectors):,} queries)")
    print(f"  Metric:             {metric_name} -> {metric.name}")
    print(f"  Window Size (N):    {window_size:,} vectors")
    print(f"  Batch Size (M):     {batch_size:,} ({batch_size / window_size * 100:.2f}% per round)")
    print(f"  Rounds:             {rounds}")
    print(f"  Search k:           {search_k}")
    print(f"  Search eps:         {search_eps_list}")
    print(f"  Edges/vertex (K):   {edges_per_vertex}")
    print(f"  Builder:            target={optimization_target}, extend_k={eff_extend_k}, improve_k={eff_improve_k}")
    print(f"  Threads:            {threads}")
    print("=" * 80)

    # Load or compute cached rolling-update ground truth
    all_gt_neighbors = get_or_create_rolling_update_ground_truth(
        base_vectors=base_vectors,
        queries=query_vectors,
        dataset_name=dataset_short_name,
        window_size=window_size,
        batch_size=batch_size,
        rounds=rounds,
        k=search_k,
        metric_name=metric_name,
        gt_data_prefix=gt_data_prefix,
        shuffled_data=shuffled_data,
        save=True,
    )

    overall_start = time.perf_counter()

    # 1. Initialize Preallocated DEG Graph
    graph = deglib.graph.create_empty(
        capacity=window_size,
        dim=dims,
        edges_per_vertex=edges_per_vertex,
        metric=metric,
    )

    builder = deglib.builder.GraphBuilder(
        graph,
        optimization_target=opt_target,
        extend_k=eff_extend_k,
        extend_eps=extend_eps,
        improve_k=eff_improve_k,
        improve_eps=improve_eps,
        improve_tries=improve_tries,
        threads=threads,
    )

    # 2. Initial Graph Build
    print(f"\n[Step 1/2] Building initial graph with {window_size:,} vectors...")
    t0 = time.perf_counter()
    initial_labels = np.arange(0, window_size, dtype=np.uint32)
    builder.add_entry(initial_labels, base_vectors[:window_size])
    builder.build(show_progress=True)
    build_time = time.perf_counter() - t0
    print(f"Initial graph built in {build_time:.2f}s ({window_size / build_time:,.0f} vec/s)\n")

    # Metrics per eps setting
    stats = {
        eps: {
            "recalls": [],
            "search_qps": [],
            "search_txn_ms": [],
            "search_time_s": [],
        }
        for eps in search_eps_list
    }
    update_per_ms_list = []
    update_time_s_list = []

    active_start_idx = 0
    next_insert_idx = window_size

    eps_headers = " | ".join([f"R@{search_k}(e={eps}) | txn/ms(e={eps})" for eps in search_eps_list])
    print(f"[Step 2/2] Running {rounds} rolling-update rounds...")
    print(f"{'Batch':>5} | {'Upd/ms':>8} | {eps_headers}")
    print("-" * (20 + 30 * len(search_eps_list)))

    for r in range(rounds):
        # Update phase: delete oldest batch_size, insert next batch_size
        t_upd0 = time.perf_counter()
        remove_labels = np.arange(active_start_idx, active_start_idx + batch_size, dtype=np.uint32)
        builder.remove_entry(remove_labels)

        new_labels = np.arange(next_insert_idx, next_insert_idx + batch_size, dtype=np.uint32)
        builder.add_entry(new_labels, base_vectors[next_insert_idx : next_insert_idx + batch_size])
        builder.build()
        update_dur_s = time.perf_counter() - t_upd0

        update_per_ms = batch_size / (update_dur_s * 1000.0)
        update_per_ms_list.append(update_per_ms)
        update_time_s_list.append(update_dur_s)

        active_start_idx += batch_size
        next_insert_idx += batch_size

        gt_labels = all_gt_neighbors[r + 1]

        row_parts = []
        for eps in search_eps_list:
            t_q0 = time.perf_counter()
            returned_labels = graph.search(
                query_vectors,
                k=search_k,
                eps_or_ef=eps,
                threads=threads,
                return_distances=False,
                unsorted=True,
            ).indices
            query_dur_s = time.perf_counter() - t_q0

            recall = compute_batch_recall(returned_labels, gt_labels)
            qps = len(query_vectors) / query_dur_s
            txn_ms = qps / 1000.0

            stats[eps]["recalls"].append(recall)
            stats[eps]["search_qps"].append(qps)
            stats[eps]["search_txn_ms"].append(txn_ms)
            stats[eps]["search_time_s"].append(query_dur_s)

            row_parts.append(f"{recall:12.4f} | {txn_ms:13.2f}")

        if (r + 1) % 10 == 0 or r == 0 or r == rounds - 1:
            print(f"{r + 1:5d} | {update_per_ms:8.2f} | " + " | ".join(row_parts))

    total_wall_time = time.perf_counter() - overall_start
    total_update_time = sum(update_time_s_list)

    # Save JSON results & print CleANN-style summary table
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"Summary ({dataset_short_name}, N={window_size:,}, {metric_name}, k={search_k}, threads={threads})")
    print("=" * 80)
    print(
        f"{'Setting':<14} | {'eps':>6} | {'Build':>7} | {'Total':>7} | "
        f"{'Recall (Start -> Mid -> End)':<29} | {'Mean R@' + str(search_k):<9} | "
        f"{'Search txn/ms (S/M/E)':<21} | {'Upd/ms':>6}"
    )
    print("-" * 120)

    size_str = (
        f"{window_size // 1_000_000}m"
        if window_size % 1_000_000 == 0
        else f"{window_size // 1_000}k"
        if window_size % 1_000 == 0
        else str(window_size)
    )
    setting_suffix = f"_{setting_name}" if setting_name else ""
    run_prefix = f"{dataset_short_name}_{size_str}_{metric_name}_{opt_target.name}_k{edges_per_vertex}"

    mid_idx = rounds // 2 - 1 if rounds >= 2 else 0
    for eps in search_eps_list:
        s = stats[eps]
        recalls = s["recalls"]
        txns = s["search_txn_ms"]
        setting_total_time = build_time + total_update_time + sum(s["search_time_s"])
        label = f"DEG-K{edges_per_vertex}-e{eps}"

        print(
            f"{label:<14} | {eps:6.3f} | {build_time:6.2f}s | {setting_total_time:6.2f}s | "
            f"{recalls[0]:.4f} -> {recalls[mid_idx]:.4f} -> {recalls[-1]:.4f}   | "
            f"{np.mean(recalls):9.4f} | "
            f"{txns[0]:5.2f} / {np.mean(txns):5.2f} / {txns[-1]:5.2f}   | "
            f"{np.mean(update_per_ms_list):6.2f}"
        )

        res_name = f"{run_prefix}_eps{eps}_t{threads}{setting_suffix}.json"
        res_payload = {
            "library": "deglib",
            "dataset": dataset_short_name,
            "window_size": window_size,
            "batch_size": batch_size,
            "rounds": rounds,
            "metric": metric_name,
            "num_threads": threads,
            "edges_per_vertex": edges_per_vertex,
            "optimization_target": optimization_target,
            "extend_k": eff_extend_k,
            "extend_eps": extend_eps,
            "improve_k": eff_improve_k,
            "improve_eps": improve_eps,
            "improve_tries": improve_tries,
            "query_k": search_k,
            "search_eps": eps,
            "build_time": build_time,
            "total_time": setting_total_time,
            "wall_time": total_wall_time,
            "recalls": recalls,
            "search_qps": s["search_qps"],
            "search_txn_ms": txns,
            "update_per_ms": update_per_ms_list,
            "mean_recall": float(np.mean(recalls)),
            "mean_search_txn_ms": float(np.mean(txns)),
            "mean_update_per_ms": float(np.mean(update_per_ms_list)),
        }
        with open(out_dir / res_name, "w", encoding="utf-8") as f:
            json.dump(res_payload, f, indent=2)

    print("=" * 120)
    print(f"JSON results saved to: {out_dir.resolve()}")

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    x_rounds = range(1, rounds + 1)

    for eps in search_eps_list:
        s = stats[eps]
        ax1.plot(x_rounds, s["recalls"], linewidth=2, label=f"DEG (K={edges_per_vertex}, eps={eps})")
        ax2.plot(x_rounds, s["search_txn_ms"], linewidth=2, label=f"Search txn/ms (eps={eps})")

    ax1.set_xlabel("Batch (Rolling Update Round)")
    ax1.set_ylabel(f"Recall@{search_k}")
    ax1.set_title(
        f"Recall@{search_k} Over Rolling Updates\n({dataset_short_name}, N={window_size:,}, {batch_size:,}/batch, t={threads})"
    )
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.set_xlabel("Batch (Rolling Update Round)")
    ax2.set_ylabel("Search Throughput (txn/ms)")
    ax2.grid(True, linestyle="--", alpha=0.6)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        x_rounds,
        update_per_ms_list,
        color="#2ca02c",
        linestyle=":",
        linewidth=2,
        label="Update Throughput (updates/ms)",
    )
    ax2_twin.set_ylabel("Update Throughput (updates/ms)", color="#2ca02c")
    ax2_twin.tick_params(axis="y", labelcolor="#2ca02c")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax2.set_title(f"Search & Update Throughput (threads={threads})")
    fig.tight_layout()

    plot_path = Path(save_plot) if save_plot else out_dir / f"{run_prefix}_t{threads}{setting_suffix}.png"
    if save_plot != "":
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=200)
        print(f"Plot saved to: {plot_path.resolve()}")

    if not no_show:
        plt.show()


def main():
    default_threads = min(os.cpu_count() or 8, 16)
    parser = argparse.ArgumentParser(
        description="DEG Sliding Window / Rolling Update Benchmark (CleANN-Compatible Protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="huffpost-256-angular",
        choices=list(DATASET_METADATA.keys()) + ["custom"],
        help="Benchmark dataset to load/download.",
    )
    parser.add_argument("--data-prefix", type=str, default=None, help="Dataset cache directory (default: DEG_DATA_PATH / ~/.cache/deg_datasets).")
    parser.add_argument("--gt-data-prefix", type=str, default=None, help="Ground-truth cache directory prefix.")
    parser.add_argument("--base-file", type=str, default=None, help="Custom .fvecs/.fbin base file (with --dataset custom).")
    parser.add_argument("--query-file", type=str, default=None, help="Custom .fvecs/.fbin query file (with --dataset custom).")
    parser.add_argument("--metric", type=str, default=None, choices=["cosine", "l2", "ip"], help="Distance metric override.")
    parser.add_argument("--window-size", type=int, default=50_000, help="Active vectors maintained in the rolling window.")
    parser.add_argument("--batch-size", type=int, default=None, help="Vectors inserted & deleted per round (default: window_size // rounds).")
    parser.add_argument("--rounds", type=int, default=100, help="Number of rolling-update rounds.")
    parser.add_argument("--edges-per-vertex", "-k", type=int, default=32, help="DEG graph edges per vertex.")
    parser.add_argument("--search-k", type=int, default=50, help="Top-k nearest neighbors to retrieve.")
    parser.add_argument("--search-eps", type=float, nargs="+", default=[0.03, 0.05, 0.08], help="One or more DEG search eps values.")
    parser.add_argument("--threads", type=int, default=default_threads, help="Thread count for build and search.")
    parser.add_argument("--optimization-target", type=str, default="StreamingData", help="GraphBuilder OptimizationTarget (StreamingData, LowLID, HighLID, Auto).")
    parser.add_argument("--extend-k", type=int, default=None, help="GraphBuilder extend_k (default: 2 * edges_per_vertex).")
    parser.add_argument("--extend-eps", type=float, default=0.1, help="GraphBuilder extend_eps.")
    parser.add_argument("--improve-k", type=int, default=None, help="GraphBuilder improve_k (default: edges_per_vertex).")
    parser.add_argument("--improve-eps", type=float, default=0.001, help="GraphBuilder improve_eps.")
    parser.add_argument("--improve-tries", type=int, default=0, help="GraphBuilder improve_tries.")
    parser.add_argument("--num-queries", type=int, default=None, help="Limit number of queries (default: use all queries in dataset).")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle base vectors with seed 42 before running.")
    parser.add_argument("--setting-name", type=str, default=None, help="Optional label appended to result filenames.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to write JSON result files.")
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive matplotlib plot window.")
    parser.add_argument("--save-plot", type=str, default=None, help="Optional custom path for plot PNG (default: saved in results/ matching run name).")

    args = parser.parse_args()

    batch_size = args.batch_size if args.batch_size is not None else args.window_size // args.rounds
    cache_dir = Path(args.data_prefix).expanduser() if args.data_prefix else get_default_cache_dir()

    if args.base_file and Path(args.base_file).is_file():
        print(f"Loading base vectors from {args.base_file}...")
        base = fbin_read(args.base_file) if args.base_file.endswith(".fbin") else fvecs_read(args.base_file)
        if args.query_file and Path(args.query_file).is_file():
            print(f"Loading query vectors from {args.query_file}...")
            queries = fbin_read(args.query_file) if args.query_file.endswith(".fbin") else fvecs_read(args.query_file)
        else:
            q_count = args.num_queries or 1000
            queries = base[:q_count].copy()
        metric_name = (args.metric or "l2").lower()
        deg_metric, should_norm = resolve_metric(metric_name)
        if should_norm:
            base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
            queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
        dataset_short_name = Path(args.base_file).stem
        gt_prefix = Path(args.gt_data_prefix).expanduser() if args.gt_data_prefix else cache_dir / dataset_short_name
    else:
        base, queries, deg_metric, metric_name, dataset_short_name, dataset_dir = load_benchmark_dataset(
            args.dataset, cache_dir=cache_dir, metric_override=args.metric
        )
        gt_prefix = Path(args.gt_data_prefix).expanduser() if args.gt_data_prefix else dataset_dir

    if args.shuffle:
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(base))
        base = np.ascontiguousarray(base[perm])

    if args.num_queries is not None and len(queries) > args.num_queries:
        queries = queries[: args.num_queries]

    run_rolling_update_benchmark(
        base_vectors=base,
        query_vectors=queries,
        dataset_short_name=dataset_short_name,
        metric=deg_metric,
        metric_name=metric_name,
        window_size=args.window_size,
        batch_size=batch_size,
        rounds=args.rounds,
        edges_per_vertex=args.edges_per_vertex,
        search_k=args.search_k,
        search_eps_list=args.search_eps,
        threads=args.threads,
        optimization_target=args.optimization_target,
        extend_k=args.extend_k,
        extend_eps=args.extend_eps,
        improve_k=args.improve_k,
        improve_eps=args.improve_eps,
        improve_tries=args.improve_tries,
        gt_data_prefix=gt_prefix,
        shuffled_data=args.shuffle,
        setting_name=args.setting_name,
        results_dir=args.results_dir,
        no_show=args.no_show,
        save_plot=args.save_plot,
    )


if __name__ == "__main__":
    main()
