import itertools
from pathlib import Path
from typing import Any, Dict, List
import yaml


def load_acorn_config(config_path: Path | None = None) -> Dict[str, Any]:
    """Loads and parses the ACORN benchmark config.yml file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yml"

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    bench = data.get("benchmark", {})
    top_k = int(bench.get("top_k", 10))
    gamma = int(bench.get("gamma", 12))

    algorithms = []
    for entry in data.get("algorithms", []):
        if entry.get("disabled", False):
            continue

        alg_name = entry.get("name", "deg-filtered")
        constructor = entry.get("constructor", "DEGFiltered")
        run_groups = entry.get("run_groups", {})

        for rg_name, rg_data in run_groups.items():
            args = rg_data.get("args", {})
            query_args = rg_data.get("query_args", {})

            algorithms.append(
                {
                    "name": alg_name,
                    "constructor": constructor,
                    "run_group": rg_name,
                    "args": {
                        "k": args.get("k", [32]),
                        "opt_target": args.get("opt_target", ["LowLID"]),
                    },
                    "query_args": {
                        "eps_or_ef": [float(v) for v in query_args.get("eps_or_ef", [])],
                    },
                }
            )

    return {
        "top_k": top_k,
        "gamma": gamma,
        "algorithms": algorithms,
    }


def get_config_grid_presets(
    algorithm_name: str | None = None,
    config_path: Path | None = None,
) -> tuple[int, int, List[Dict[str, Any]]]:
    """
    Returns `(top_k, gamma, grid)` where `grid` is the Cartesian product of build `args`
    defined in config.yml.
    """
    cfg = load_acorn_config(config_path)
    top_k = cfg["top_k"]
    gamma = cfg["gamma"]

    grid: List[Dict[str, Any]] = []
    for alg in cfg["algorithms"]:
        if algorithm_name and alg["name"] != algorithm_name:
            continue

        alg_args = alg["args"]
        for opt_target, k in itertools.product(alg_args["opt_target"], alg_args["k"]):
            grid.append(
                {
                    "alg_name": alg["name"],
                    "constructor": alg["constructor"],
                    "args": {
                        "k": int(k),
                        "opt_target": str(opt_target),
                    },
                    "query_args": alg["query_args"],
                }
            )

    return top_k, gamma, grid
