import argparse
import colorsys
import csv
import json
from pathlib import Path
import re
import webbrowser

from dataset import get_default_cache_dir


def load_acorn_csv(csv_path: Path) -> list[dict]:
    """Loads results from ACORN's `bench_fig7a.cpp` output CSV (`method,efs,recall_at_10,qps,tti_sec`)."""
    grouped: dict[str, dict] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row["method"].strip()
            efs = int(float(row["efs"]))
            rec = float(row["recall_at_10"])
            qps = float(row["qps"])
            if method not in grouped:
                grouped[method] = {
                    "label": f"{method} (ACORN C++)",
                    "algo": method.lower().replace(" ", "-"),
                    "opt_target": "acorn",
                    "k": 32,
                    "recalls": [],
                    "qps": [],
                    "search_params": [],
                    "is_baseline": True,
                }
            grouped[method]["recalls"].append(rec)
            grouped[method]["qps"].append(qps)
            grouped[method]["search_params"].append(f"efs={efs}" if efs > 0 else "brute-force")
    return list(grouped.values())


def parse_benchmark_log(log_path: Path) -> tuple[str, str, int, int, float | None, list[dict]]:
    """Parses an `examples/acorn` benchmark log file into `results_series`."""
    dataset_name = "SIFT1M"
    instruction_set = "AVX2"
    search_k = 10
    gamma = 12
    selectivity: float | None = None
    results_series: list[dict] = []
    current_entry: dict | None = None

    ds_re = re.compile(r"Selected Dataset:\s*(.+)")
    sel_re = re.compile(r"Selectivity=([0-9.]+)%")
    cfg_re = re.compile(r"Index Config:\s*Algo=([^,]+),\s*K=(\d+),\s*Opt=([^,]+),\s*Gamma=(\d+)")
    eval_re = re.compile(r"Evaluating filtered top-(\d+)")
    pt_re = re.compile(
        r"^\s*(ef\s+\d+|eps\s+[0-9.]+)\s+recall@(\d+):\s+([0-9.]+)\s+([0-9]+)\s+us/query\s+([0-9.]+)\s+QPS"
    )

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ds_re.search(line)
            if m:
                dataset_name = m.group(1).strip()
                continue
            m = sel_re.search(line)
            if m:
                selectivity = float(m.group(1)) / 100.0
                continue
            m = cfg_re.search(line)
            if m:
                if current_entry and current_entry["recalls"]:
                    results_series.append(current_entry)
                algo, k_str, opt_target, gamma_str = m.groups()
                gamma = int(gamma_str)
                current_entry = {
                    "label": f"{algo} (Opt={opt_target}, K={k_str}, gamma={gamma})",
                    "algo": algo.lower(),
                    "opt_target": opt_target,
                    "k": int(k_str),
                    "recalls": [],
                    "qps": [],
                    "search_params": [],
                }
                continue
            m = eval_re.search(line)
            if m:
                search_k = int(m.group(1))
                continue
            m = pt_re.search(line)
            if m and current_entry is not None:
                param_raw, _, rec_str, _, qps_str = m.groups()
                current_entry["recalls"].append(float(rec_str))
                current_entry["qps"].append(float(qps_str))
                current_entry["search_params"].append("=".join(param_raw.split()))

    if current_entry and current_entry["recalls"]:
        results_series.append(current_entry)

    return dataset_name, instruction_set, search_k, gamma, selectivity, results_series


def export_interactive_html(
    dataset_name: str,
    instruction_set: str,
    search_k: int,
    gamma: int,
    results_series: list[dict],
    html_path: Path,
    acorn_csv: Path | None = None,
    selectivity: float | None = None,
) -> None:
    """Exports a standalone interactive Plotly HTML chart for filtered Recall@K vs QPS."""
    all_series = list(results_series)
    if acorn_csv is not None and acorn_csv.exists():
        all_series.extend(load_acorn_csv(acorn_csv))

    if not all_series:
        print("No benchmark series data found to plot.")
        return

    opt_hues = {"lowlid": 0.60, "streamingdata": 0.33, "highlid": 0.02, "acorn": 0.08}
    k_vals = sorted({int(e.get("k", 32)) for e in all_series if not e.get("is_baseline")})
    min_k = min(k_vals) if k_vals else 16
    max_k = max(k_vals) if k_vals else 48

    traces = []
    all_recalls = []
    all_qps = []

    baseline_colors = ["#e11d48", "#f59e0b", "#8b5cf6", "#06b6d4", "#64748b"]
    baseline_idx = 0

    for entry in all_series:
        recalls = entry.get("recalls", [])
        qps = entry.get("qps", [])
        if not (recalls and qps):
            continue

        all_recalls.extend(recalls)
        all_qps.extend(qps)

        if entry.get("is_baseline"):
            color = baseline_colors[baseline_idx % len(baseline_colors)]
            baseline_idx += 1
            dash = "dot"
            symbol = "diamond"
        else:
            opt_target = str(entry.get("opt_target", "lowlid")).lower().strip()
            k = int(entry.get("k", 32))
            hue = opt_hues.get(opt_target, 0.60)
            k_ratio = (k - min_k) / (max_k - min_k) if max_k > min_k else 0.5
            lightness = 0.62 - 0.28 * k_ratio
            saturation = 0.55 + 0.40 * k_ratio
            r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
            color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
            algo = str(entry.get("algo", "")).lower()
            dash = "dash" if "postfilter" in algo else "solid"
            symbol = "square" if "postfilter" in algo else "circle"

        hover_texts = [
            f"<b>{entry['label']}</b><br>"
            f"Param: {p}<br>"
            f"Recall@{search_k}: {rec:.4f}<br>"
            f"QPS: {q:,.1f}"
            for p, rec, q in zip(entry.get("search_params", [""] * len(recalls)), recalls, qps)
        ]

        traces.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": entry["label"],
                "x": recalls,
                "y": qps,
                "text": hover_texts,
                "hoverinfo": "text",
                "line": {"color": color, "width": 2.4, "dash": dash},
                "marker": {"color": color, "size": 7, "symbol": symbol},
            }
        )

    sel_pct = (selectivity * 100.0) if selectivity is not None else (100.0 / max(gamma, 1))
    min_rec = max(0.0, min(all_recalls) - 0.05) if all_recalls else 0.0
    layout = {
        "title": {
            "text": (
                f"ACORN-Style Filtered ANNS Benchmark — {dataset_name} "
                f"(Recall@{search_k}, Selectivity={sel_pct:.1f}%, {instruction_set})"
            ),
            "font": {"size": 18, "color": "#f8fafc"},
        },
        "paper_bgcolor": "#0f172a",
        "plot_bgcolor": "#1e293b",
        "font": {"color": "#e2e8f0", "family": "Inter, Segoe UI, sans-serif"},
        "xaxis": {
            "title": f"Recall@{search_k}",
            "range": [min_rec, 1.01],
            "gridcolor": "#334155",
            "zerolinecolor": "#475569",
        },
        "yaxis": {
            "title": "Queries Per Second (QPS, 1 thread)",
            "type": "linear",
            "gridcolor": "#334155",
            "zerolinecolor": "#475569",
        },
        "legend": {
            "bgcolor": "rgba(15, 23, 42, 0.85)",
            "bordercolor": "#334155",
            "borderwidth": 1,
            "font": {"size": 11},
        },
        "hovermode": "closest",
        "margin": {"l": 70, "r": 30, "t": 70, "b": 60},
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ACORN Filtered Benchmark — {dataset_name}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ margin: 0; padding: 0; background: #0f172a; color: #e2e8f0; font-family: Inter, Segoe UI, sans-serif; }}
    #chart {{ width: 100vw; height: 100vh; }}
  </style>
</head>
<body>
  <div id="chart"></div>
  <script>
    const traces = {json.dumps(traces)};
    const layout = {json.dumps(layout)};
    Plotly.newPlot('chart', traces, layout, {{ responsive: true, scrollZoom: true }});
  </script>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(f"Saved interactive plot to {html_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ACORN-style filtered DEG benchmark logs")
    parser.add_argument("--dataset", "-d", type=str, default="sift1m", help="Dataset key ('sift1m' or 'synthetic')")
    parser.add_argument("--log", "-l", type=Path, default=None, help="Explicit path to benchmark log file")
    parser.add_argument("--acorn-csv", type=Path, default=None, help="Optional CSV from ACORN bench_fig7a.cpp to overlay")
    parser.add_argument("--cache-dir", "-c", type=Path, default=None, help="Base cache directory")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output HTML path")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    cache_dir = args.cache_dir or get_default_cache_dir()
    if args.log is not None:
        log_path = args.log
    else:
        sub = "sift" if args.dataset.lower() in ("sift", "sift1m") else "acorn_synthetic_50000_1000"
        log_path = cache_dir / sub / "acorn" / f"{args.dataset}_filtered_benchmark.log"

    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    dataset_name, instruction_set, search_k, gamma, selectivity, series = parse_benchmark_log(log_path)
    html_path = args.output or log_path.with_suffix(".html")
    export_interactive_html(
        dataset_name=dataset_name,
        instruction_set=instruction_set,
        search_k=search_k,
        gamma=gamma,
        results_series=series,
        html_path=html_path,
        acorn_csv=args.acorn_csv,
        selectivity=selectivity,
    )
    if not args.no_open:
        webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    main()
