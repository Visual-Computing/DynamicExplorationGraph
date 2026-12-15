import argparse
import csv
import multiprocessing
import os
import sys
import time
from pathlib import Path

import deglib
import numpy as np

from dataset import get_default_cache_dir, load_acorn_dataset
from module import DEGFiltered, DEGPostfilter
from plot import export_interactive_html
from presets import get_config_grid_presets


class TeeLogger:
    """Duplicates stream writes to both the terminal stream and a log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, message):
        self.stream.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()


def get_physical_core_ids() -> list[int]:
    """Returns primary logical processor IDs for physical CPU cores (excluding SMT siblings)."""
    try:
        import psutil

        logical = psutil.cpu_count(logical=True) or 1
        physical = psutil.cpu_count(logical=False) or logical
        if logical == 2 * physical:
            return list(range(0, logical, 2))
        return list(range(physical))
    except Exception:
        total = os.cpu_count() or 2
        return list(range(0, total, 2)) if total > 1 else [0]


def set_cpu_affinity(cpu_ids: list[int] | None = None, label: str = "physical core(s) (no HT)") -> None:
    """Pins the current process to `cpu_ids`."""
    if cpu_ids is None:
        cpu_ids = get_physical_core_ids()
    try:
        import psutil

        p = psutil.Process()
        p.cpu_affinity(cpu_ids)
        print(f"Process CPU affinity pinned to {label}: {p.cpu_affinity()}")
    except Exception as e:
        if hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, cpu_ids)
                print(f"Process CPU affinity pinned to {label}: {sorted(os.sched_getaffinity(0))}")
                return
            except Exception as e2:
                print(f"Warning: Could not set CPU affinity: {e2}", file=sys.stderr)
        else:
            print(f"Warning: Could not set CPU affinity: {e}", file=sys.stderr)


def compute_filtered_linear_baseline(
    base_vecs: np.ndarray,
    query_vecs: np.ndarray,
    base_meta: np.ndarray,
    query_meta: np.ndarray,
    metric: deglib.distances.Metric,
    sample_size: int = 20,
) -> float:
    """Estimates prefilter brute-force time per query over the matching attribute subset."""
    n_query = len(query_vecs)
    q_count = min(sample_size, n_query)
    if q_count == 0:
        return 0.0

    # Pre-split base_vecs by attribute for realistic prefilter scan timing
    is_mask_matrix = base_meta.ndim == 2
    subset_by_attr: dict[int, np.ndarray] = {}
    for attr in np.unique(query_meta[:q_count]):
        mask = (base_meta[attr] != 0) if is_mask_matrix else (base_meta == attr)
        subset_by_attr[int(attr)] = np.ascontiguousarray(base_vecs[mask])

    t0 = time.perf_counter()
    for qi in range(q_count):
        sub = subset_by_attr[int(query_meta[qi])]
        if len(sub) > 0:
            _ = metric.compute_distances(query_vecs[qi], sub)
    elapsed = time.perf_counter() - t0
    us_per_query = (elapsed / q_count) * 1e6
    qps = q_count / max(elapsed, 1e-9)
    print(f"\n--- Prefilter Linear Scan Baseline ---")
    print(f"Prefilter Scan ({q_count} queries): {us_per_query:.1f} us/query ({qps:.1f} QPS)")
    return us_per_query


def compute_recall_at_k(results_indices: list[np.ndarray], gt_ids: np.ndarray, top_k: int) -> float:
    """Computes Recall@k matching `bench_fig7a.cpp` (ignores gt entries < 0)."""
    total_hits = 0
    total_valid = 0
    for qi, ret in enumerate(results_indices):
        g_row = gt_ids[qi, :top_k]
        valid = g_row[g_row >= 0]
        total_valid += len(valid)
        if len(valid) > 0 and len(ret) > 0:
            ret_set = set(int(x) for x in ret[:top_k] if x >= 0)
            for g in valid:
                if int(g) in ret_set:
                    total_hits += 1
    return total_hits / max(total_valid, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ACORN Fig 7a filtered ANNS benchmark reproduction with DEG"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="sift1m",
        choices=["sift1m", "sift", "paper", "laion", "synthetic"],
        help="Dataset to benchmark (default: sift1m)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory containing sift_base.fvecs and sift_query.fvecs",
    )
    parser.add_argument("--n", type=int, default=0, help="Max number of base vectors (0 = all)")
    parser.add_argument("--nq", type=int, default=0, help="Max number of query vectors (0 = all)")
    parser.add_argument("--gamma", type=int, default=0, help="Override attribute cardinality gamma (default: config.yml)")
    parser.add_argument("--top-k", type=int, default=0, help="Override Recall@K target (default: config.yml)")
    parser.add_argument(
        "--algorithm",
        "-a",
        type=str,
        default=None,
        choices=["deg-filtered", "deg-postfilter", "all"],
        help="Select algorithm to benchmark (default: all enabled in config.yml)",
    )
    parser.add_argument("--trials", type=int, default=1, help="Number of timing trials per parameter (default: 1)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yml")
    parser.add_argument("--cache-dir", "-c", type=Path, default=None, help="Cache directory for datasets & graphs")
    parser.add_argument(
        "--cpu",
        "--cpu-affinity",
        dest="cpu_affinity",
        type=int,
        nargs="+",
        default=None,
        help="Pin process to specific CPU core ID(s)",
    )
    parser.add_argument("--acorn-csv", type=Path, default=None, help="Optional ACORN bench_fig7a CSV to overlay in plot")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path")
    parser.add_argument("--no-show", action="store_true", help="Do not open browser window at completion")
    parser.add_argument("--no-stop", action="store_true", help="Do not abort sweep when slower than prefilter baseline")
    args = parser.parse_args()

    cache_dir = args.cache_dir or get_default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    alg_filter = None if args.algorithm in (None, "all") else args.algorithm
    cfg_top_k, cfg_gamma, configs_to_run = get_config_grid_presets(
        algorithm_name=alg_filter, config_path=args.config
    )
    top_k = args.top_k if args.top_k > 0 else cfg_top_k
    gamma = args.gamma if args.gamma > 0 else cfg_gamma

    base_vecs, query_vecs, base_meta, query_meta, gt_ids, meta = load_acorn_dataset(
        dataset_key=args.dataset,
        cache_dir=cache_dir,
        gamma=gamma,
        top_k=top_k,
        max_n=args.n,
        max_nq=args.nq,
        data_dir=args.data_dir,
    )

    acorn_dir: Path = meta["acorn_dir"]
    dataset_dir: Path = meta["dataset_dir"]
    gamma = int(meta["gamma"])
    metric_str = meta["metric"]
    log_file_path = acorn_dir / f"{meta['key']}_filtered_benchmark.log"
    log_file = open(log_file_path, "a", encoding="utf-8")
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeLogger(original_stdout, log_file)
    sys.stderr = TeeLogger(original_stderr, log_file)

    try:
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting ACORN-style Filtered DEG Benchmark")
        print(f"Log file: {log_file_path.resolve()}")
        print(f"Selected Dataset: {meta['name']}")
        print(
            f"N={meta['n_base']:,}, nq={meta['n_query']:,}, D={meta['dim']}, k={top_k}, "
            f"gamma={gamma}, Selectivity={meta['selectivity'] * 100:.2f}%"
        )

        set_cpu_affinity(args.cpu_affinity)

        metric_enum = (
            deglib.Metric.FP32_L2
            if metric_str.lower().strip() in ("euclidean", "l2")
            else deglib.Metric.FP32_InnerProduct
        )
        instruction_set = metric_enum.get_instruction().name
        print(f"Metric: {metric_enum.name} ({instruction_set})")
        print(
            f"Hardware AVX2: {deglib.cpu.has_avx2()}, AVX-512: {deglib.cpu.has_avx512()}"
        )

        prefilter_us = compute_filtered_linear_baseline(
            base_vecs, query_vecs, base_meta, query_meta, metric_enum
        )

        results_series = []
        csv_rows = []
        n_queries = len(query_vecs)

        print("\n=======================================================")
        print(f"Running Filtered ANNS Benchmark ({len(configs_to_run)} graph config(s))")
        print("=======================================================")

        for cfg_idx, cfg in enumerate(configs_to_run):
            cfg_args = cfg["args"]
            k = cfg_args["k"]
            opt_target = cfg_args["opt_target"]
            constructor_name = cfg["constructor"]
            alg_name = cfg["alg_name"]

            if constructor_name == "DEGPostfilter":
                adapter = DEGPostfilter(metric=metric_str, k=k, opt_target=opt_target)
            else:
                adapter = DEGFiltered(metric=metric_str, k=k, opt_target=opt_target)

            print(f"\n--- [{cfg_idx + 1}/{len(configs_to_run)}] {alg_name} (K={k}, Opt={opt_target}) ---")
            tti_sec = adapter.fit(base_vecs, base_meta, gamma=gamma, dataset_dir=dataset_dir)
            time.sleep(1.0)

            print(f"Index Config: Algo={alg_name}, K={k}, Opt={opt_target}, Gamma={gamma}")

            raw_params = cfg["query_args"]["eps_or_ef"]
            ef_values = sorted([v for v in raw_params if v >= 1.0])
            eps_values = sorted([v for v in raw_params if v < 1.0])
            param_groups = []
            if ef_values:
                param_groups.append(("ef", ef_values))
            if eps_values:
                param_groups.append(("eps", eps_values))

            # Warmup
            if param_groups and n_queries > 0:
                adapter.set_query_arguments(param_groups[0][1][0])
                for qi in range(min(100, n_queries)):
                    adapter.query(query_vecs[qi], top_k, int(query_meta[qi]))

            print(f"\nEvaluating filtered top-{top_k} search (gamma={gamma}):")
            recalls, qps_list, search_params = [], [], []

            for param_type, group_vals in param_groups:
                for val in group_vals:
                    adapter.set_query_arguments(val)
                    best_elapsed = float("inf")
                    last_results: list[np.ndarray] = []

                    for _ in range(max(1, args.trials)):
                        results_indices: list[np.ndarray] = []
                        t_total = 0.0
                        for qi in range(n_queries):
                            attr = int(query_meta[qi])
                            t0 = time.perf_counter()
                            cands = adapter.query(query_vecs[qi], top_k, attr)
                            t_total += time.perf_counter() - t0
                            results_indices.append(np.array(cands, dtype=np.int64, copy=True))
                        if t_total < best_elapsed:
                            best_elapsed = t_total
                            last_results = results_indices

                    recall = compute_recall_at_k(last_results, gt_ids, top_k)
                    qps = n_queries / max(best_elapsed, 1e-9)
                    us_per_q = int((best_elapsed / max(n_queries, 1)) * 1e6)

                    is_ef = param_type == "ef"
                    param_tag = f"ef={int(round(val))}" if is_ef else f"eps={val:g}"
                    recalls.append(recall)
                    qps_list.append(qps)
                    search_params.append(param_tag)

                    csv_rows.append(
                        {
                            "method": f"{alg_name}(K={k},{opt_target})",
                            "efs": int(round(val)) if is_ef else val,
                            "recall_at_10": f"{recall:.6f}",
                            "qps": f"{qps:.2f}",
                            "tti_sec": f"{tti_sec:.3f}",
                        }
                    )

                    lbl = f"ef  {int(round(val)):4d}" if is_ef else f"eps {val:6.3f}"
                    print(
                        f"  {lbl} \trecall@{top_k}: {recall:.5f} \t{us_per_q:6d} us/query \t{qps:9.1f} QPS \tsearch time: {int(best_elapsed * 1000):6d}ms"
                    )

                    if not args.no_stop and prefilter_us > 0 and us_per_q > prefilter_us * 2.0 and qps < 1000:
                        print(f"  ABORTED {param_type.upper()} ({us_per_q} us/query > 2x prefilter baseline)")
                        break

                    if recall > 0.999:
                        print(f"  Reached recall > 0.999 for {param_type.upper()}, stopping further iterations.")
                        break

            results_series.append(
                {
                    "label": f"{alg_name} (Opt={opt_target}, K={k}, gamma={gamma})",
                    "algo": alg_name,
                    "opt_target": opt_target,
                    "k": k,
                    "recalls": recalls,
                    "qps": qps_list,
                    "search_params": search_params,
                }
            )

        if args.out_csv is not None:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["method", "efs", "recall_at_10", "qps", "tti_sec"])
                writer.writeheader()
                writer.writerows(csv_rows)
            print(f"\nSaved CSV results to {args.out_csv}")

        html_path = acorn_dir / f"{meta['key']}_filtered_benchmark.html"
        export_interactive_html(
            dataset_name=meta["name"],
            instruction_set=instruction_set,
            search_k=top_k,
            gamma=gamma,
            results_series=results_series,
            html_path=html_path,
            acorn_csv=args.acorn_csv,
            selectivity=meta["selectivity"],
        )
        if not args.no_show:
            import webbrowser

            webbrowser.open(html_path.as_uri())
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
