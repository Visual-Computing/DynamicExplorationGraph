import os
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np

import h5py
from deglib.distances import Metric


def ivecs_read(filename: str | Path) -> np.ndarray:
    """Read .ivecs vector file."""
    a = np.fromfile(filename, dtype=np.int32)
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].copy()


def fvecs_read(filename: str | Path) -> np.ndarray:
    """Read .fvecs vector file."""
    return ivecs_read(filename).view(np.float32)


def fbin_read(filename: str | Path) -> np.ndarray:
    """Read .fbin binary file (count: uint32, dim: uint32, data: float32[count * dim])."""
    with open(filename, "rb") as f:
        count = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
        dim = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
        data = np.fromfile(f, dtype=np.float32, count=count * dim)
        return data.reshape(count, dim)


DATASET_METADATA: Dict[str, Dict[str, Any]] = {
    "redcaps": {
        "short_name": "redcaps",
        "name": "RedCaps-512",
        "url": "https://zenodo.org/records/13137120/files/redcaps-512-angular.hdf5?download=1",
        "file": "redcaps-512-angular.hdf5",
        "folder": "redcaps",
        "format": "hdf5",
        "metric_name": "cosine",
        "metric": Metric.FP32_L2,
        "dim": 512,
    },
    "redcaps-512-angular": {
        "short_name": "redcaps",
        "name": "RedCaps-512",
        "url": "https://zenodo.org/records/13137120/files/redcaps-512-angular.hdf5?download=1",
        "file": "redcaps-512-angular.hdf5",
        "folder": "redcaps",
        "format": "hdf5",
        "metric_name": "cosine",
        "metric": Metric.FP32_L2,
        "dim": 512,
    },
    "huffpost": {
        "short_name": "huffpost",
        "name": "HuffPost-256",
        "url": "https://zenodo.org/api/records/13137331/files/huffpost-256-angular.hdf5/content",
        "file": "huffpost-256-angular.hdf5",
        "folder": "huffpost",
        "format": "hdf5",
        "metric_name": "cosine",
        "metric": Metric.FP32_L2,
        "dim": 256,
    },
    "huffpost-256-angular": {
        "short_name": "huffpost",
        "name": "HuffPost-256",
        "url": "https://zenodo.org/api/records/13137331/files/huffpost-256-angular.hdf5/content",
        "file": "huffpost-256-angular.hdf5",
        "folder": "huffpost",
        "format": "hdf5",
        "metric_name": "cosine",
        "metric": Metric.FP32_L2,
        "dim": 256,
    },
}


def get_default_cache_dir() -> Path:
    """Returns the default dataset cache directory (DEG_DATA_PATH, DEG_CACHE_DIR, or ~/.cache/deg_datasets)."""
    env_dir = os.environ.get("DEG_DATA_PATH") or os.environ.get("DEG_CACHE_DIR")
    if env_dir:
        path = Path(env_dir).expanduser()
    else:
        path = Path.home() / ".cache" / "deg_datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_metric(metric_name: str) -> Tuple[Metric, bool]:
    """Maps a metric name ('cosine', 'l2', 'ip') to (deglib.Metric, normalize_vectors)."""
    m = metric_name.lower()
    if m in ("cosine", "angular"):
        # Unit-normalized vectors under L2 distance preserve exact cosine ranking
        return Metric.FP32_L2, True
    if m in ("l2", "euclidean"):
        return Metric.FP32_L2, False
    if m in ("ip", "mips"):
        return Metric.FP32_InnerProduct, False
    raise ValueError(f"Unsupported metric '{metric_name}'. Choose from: cosine, l2, ip")


def download_file(url: str, dest_path: Path):
    """
    Downloads a file from url to dest_path with automatic resume support.
    Uses system curl with resume flag (-C -) if available, or Python requests with Range header.
    """
    import shutil
    import subprocess

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = temp_path.stat().st_size if temp_path.is_file() else 0
    if existing_bytes > 0:
        print(f"Resuming download from byte offset {existing_bytes:,} ({existing_bytes / (1024 * 1024):.1f} MB)...")

    if shutil.which("curl"):
        print(f"Downloading {url}\n  -> {dest_path} (via curl with resume)...")
        cmd = [
            "curl",
            "-L",
            "-C", "-",
            "--retry", "10",
            "--retry-delay", "3",
            "-o", str(temp_path),
            url,
        ]
        ret = subprocess.run(cmd)
        if ret.returncode == 0 and temp_path.is_file():
            if dest_path.exists():
                dest_path.unlink()
            temp_path.rename(dest_path)
            print(f"\nDownload complete: {dest_path}")
            return
        elif ret.returncode != 0:
            print(f"curl exited with code {ret.returncode}, attempting Python resume fallback...")

    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "*/*",
        "Referer": "https://zenodo.org/",
    }

    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    session = requests.Session()
    response = session.get(url, headers=headers, stream=True, allow_redirects=True, timeout=60)

    if response.status_code == 206:
        mode = "ab"
        downloaded = existing_bytes
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            total_size = int(content_range.split("/")[-1])
        else:
            total_size = existing_bytes + int(response.headers.get("Content-Length", 0))
    elif response.status_code == 200:
        mode = "wb"
        downloaded = 0
        total_size = int(response.headers.get("Content-Length", 0))
    else:
        response.raise_for_status()
        return

    block_size = 4 * 1024 * 1024
    with open(temp_path, mode) as out_file:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = downloaded * 100 // total_size
                    mb = downloaded / (1024 * 1024)
                    total_mb = total_size / (1024 * 1024)
                    print(f"\rProgress: {percent}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)
                else:
                    mb = downloaded / (1024 * 1024)
                    print(f"\rDownloaded: {mb:.1f} MB", end="", flush=True)

    print()
    if dest_path.exists():
        dest_path.unlink()
    temp_path.rename(dest_path)
    print(f"Download complete: {dest_path}")


def ensure_dataset(dataset_key: str, cache_dir: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    """
    Ensures that the dataset directory and file exist under <cache_dir>/<dataset_folder>/.
    Returns (dataset_dir, data_file_path, meta).
    """
    key = dataset_key.lower()
    if key not in DATASET_METADATA:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from: {list(DATASET_METADATA.keys())}")

    meta = DATASET_METADATA[key]
    dataset_dir = cache_dir / meta["folder"]
    dataset_dir.mkdir(parents=True, exist_ok=True)

    fmt = meta["format"]

    if fmt == "hdf5":
        target_file = dataset_dir / meta["file"]
        part_file = dataset_dir / (meta["file"] + ".part")

        legacy_file = cache_dir / meta["file"]
        legacy_part = cache_dir / (meta["file"] + ".part")
        if not target_file.is_file() and legacy_file.is_file():
            print(f"Moving {legacy_file} -> {target_file}...")
            legacy_file.rename(target_file)
        if not target_file.is_file() and not part_file.is_file() and legacy_part.is_file():
            print(f"Moving {legacy_part} -> {part_file}...")
            legacy_part.rename(part_file)

        if not target_file.is_file():
            download_file(meta["url"], target_file)

        return dataset_dir, target_file, meta

    raise ValueError(f"Unsupported dataset format '{fmt}'")


def load_benchmark_dataset(
    dataset_key: str = "redcaps",
    cache_dir: Path | None = None,
    metric_override: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, Metric, str, str, Path]:
    """
    Downloads (if necessary) and loads base vectors, query vectors, and metadata.
    Returns: (base_vecs, query_vecs, deg_metric, metric_name, dataset_short_name, dataset_dir)
    """
    if cache_dir is None:
        cache_dir = get_default_cache_dir()

    key = dataset_key.lower()
    dataset_dir, file_path, meta = ensure_dataset(key, cache_dir)
    metric_name = (metric_override or meta["metric_name"]).lower()
    deg_metric, should_normalize = resolve_metric(metric_name)

    print(f"Reading HDF5 dataset from {file_path}...")
    with h5py.File(file_path, "r") as h5:
        base_vecs = np.ascontiguousarray(h5["train"], dtype=np.float32)
        query_vecs = np.ascontiguousarray(h5["test"], dtype=np.float32)

    if should_normalize:
        norms = np.linalg.norm(base_vecs[:100], axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            print("Normalizing base and query embeddings to unit length...")
            base_vecs /= np.maximum(np.linalg.norm(base_vecs, axis=1, keepdims=True), 1e-12)
            query_vecs /= np.maximum(np.linalg.norm(query_vecs, axis=1, keepdims=True), 1e-12)

    return base_vecs, query_vecs, deg_metric, metric_name, meta["short_name"], dataset_dir


def compute_exact_topk(
    active_labels: np.ndarray,
    active_features: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    metric_name: str = "cosine",
    query_batch_size: int = 256,
    base_chunk_size: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact top-k ground truth labels and distances for queries over active_features.
    Matches CleANN's compute_exact_groundtruth convention.
    """
    n_base = len(active_features)
    n_queries = len(queries)
    eff_k = min(k, n_base)
    m = metric_name.lower()

    base_f = np.ascontiguousarray(active_features, dtype=np.float32)
    queries_f = np.ascontiguousarray(queries, dtype=np.float32)

    if m in ("angular", "cosine"):
        b_norms = np.linalg.norm(base_f, axis=1, keepdims=True)
        q_norms = np.linalg.norm(queries_f, axis=1, keepdims=True)
        base_f = base_f / np.maximum(b_norms, 1e-12)
        queries_f = queries_f / np.maximum(q_norms, 1e-12)
        use_ip = True
    elif m in ("ip", "mips"):
        use_ip = True
    elif m in ("euclidean", "l2"):
        use_ip = False
    else:
        raise ValueError(f"Unsupported metric for GT computation: {metric_name}")

    if not use_ip:
        base_sq = np.sum(base_f * base_f, axis=1)

    gt_ids = np.empty((n_queries, eff_k), dtype=np.int64)
    gt_dists = np.empty((n_queries, eff_k), dtype=np.float32)

    for q_start in range(0, n_queries, query_batch_size):
        q_end = min(q_start + query_batch_size, n_queries)
        q_batch = queries_f[q_start:q_end]
        if not use_ip:
            q_sq = np.sum(q_batch * q_batch, axis=1, keepdims=True)

        best_dists = np.full((q_end - q_start, eff_k), np.inf, dtype=np.float32)
        best_idx = np.full((q_end - q_start, eff_k), -1, dtype=np.int64)

        for b_start in range(0, n_base, base_chunk_size):
            b_end = min(b_start + base_chunk_size, n_base)
            b_chunk = base_f[b_start:b_end]
            dots = q_batch @ b_chunk.T
            if use_ip:
                dists = -dots
            else:
                dists = q_sq + base_sq[b_start:b_end][None, :] - 2.0 * dots
                np.maximum(dists, 0.0, out=dists)

            chunk_k = min(eff_k, b_end - b_start)
            part_idx = np.argpartition(dists, chunk_k - 1, axis=1)[:, :chunk_k]
            row_idx = np.arange(q_end - q_start)[:, None]
            part_dists = dists[row_idx, part_idx]
            part_global = b_start + part_idx

            merged_dists = np.concatenate([best_dists, part_dists], axis=1)
            merged_idx = np.concatenate([best_idx, part_global], axis=1)
            top_k = np.argpartition(merged_dists, eff_k - 1, axis=1)[:, :eff_k]
            best_dists = merged_dists[row_idx, top_k]
            best_idx = merged_idx[row_idx, top_k]

        order = np.argsort(best_dists, axis=1)
        row_idx = np.arange(q_end - q_start)[:, None]
        sorted_pos = best_idx[row_idx, order]
        gt_ids[q_start:q_end] = active_labels[sorted_pos]
        gt_dists[q_start:q_end] = best_dists[row_idx, order]

    return gt_ids, gt_dists


def get_or_create_rolling_update_ground_truth(
    base_vectors: np.ndarray,
    queries: np.ndarray,
    dataset_name: str,
    window_size: int,
    batch_size: int,
    rounds: int,
    k: int,
    metric_name: str = "cosine",
    gt_data_prefix: Path | None = None,
    shuffled_data: bool = False,
    save: bool = True,
) -> np.ndarray:
    """
    Loads or computes exact Top-k rolling-update ground truth in CleANN's HDF5 format.
    Returns an int64 array of shape (rounds + 1, len(queries), k) where index 0 is the
    initial window [0, window_size) and index r (1..rounds) is [r*batch_size, r*batch_size + window_size).
    """
    suffix = "_shuffled" if shuffled_data else ""
    if gt_data_prefix is None:
        base_dir = get_default_cache_dir() / dataset_name
    else:
        base_dir = Path(gt_data_prefix).expanduser()

    gt_dir = base_dir / "groundtruth" / f"{dataset_name}_{metric_name}_{window_size}_{rounds}{suffix}"
    gt_file = gt_dir / f"{dataset_name}_{window_size}_rolling_update_gt.hdf5"

    if gt_file.is_file():
        with h5py.File(gt_file, "r") as f:
            file_rounds = int(f.attrs.get("batch_num", -1))
            file_metric = str(f.attrs.get("metric", ""))
            neighbors = f["neighbors"]
            if (
                file_rounds == rounds
                and file_metric == metric_name
                and neighbors.shape[0] >= rounds + 1
                and neighbors.shape[1] >= len(queries)
                and neighbors.shape[2] >= k
            ):
                print(f"Loaded cached rolling-update ground truth from {gt_file}")
                return np.array(neighbors[: rounds + 1, : len(queries), :k], dtype=np.int64)

    print(
        f"Computing rolling-update ground truth ({rounds + 1} batches x {len(queries):,} queries x k={k})..."
    )
    all_ids = np.empty((rounds + 1, len(queries), k), dtype=np.int64)
    all_dists = np.empty((rounds + 1, len(queries), k), dtype=np.float32)

    for idx in range(rounds + 1):
        start = idx * batch_size
        end = start + window_size
        active_labels = np.arange(start, end, dtype=np.int64)
        gt_ids, gt_dists = compute_exact_topk(
            active_labels,
            base_vectors[start:end],
            queries,
            k=k,
            metric_name=metric_name,
        )
        all_ids[idx] = gt_ids
        all_dists[idx] = gt_dists
        if (idx + 1) % 10 == 0 or idx == rounds:
            print(f"  GT progress: {idx + 1}/{rounds + 1} batches")

    if save:
        gt_dir.mkdir(parents=True, exist_ok=True)
        with h5py.File(gt_file, "w") as f:
            f.attrs["batch_num"] = rounds
            f.attrs["metric"] = metric_name
            f.create_dataset("neighbors", data=all_ids)
            f.create_dataset("distances", data=all_dists)
        print(f"Saved rolling-update ground truth to {gt_file}")

    return all_ids
