"""
dataset.py — Helper utilities for downloading and loading SISAP Task datasets (HDF5 format).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path
import numpy as np
import h5py

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "deg_datasets"

HF_2026_REPO_ID = "SISAP-Challenges/SISAP2026"
HF_SMALL_FILE = "wikipedia-small/benchmark-dev-wikipedia-bge-m3-small.h5"
HF_LARGE_FILE = "wikipedia/benchmark-dev-wikipedia-bge-m3.h5"

HF_2025_REPO_ID = "SISAP-Challenges/SISAP2025"
HF_GOOAQ_FILE = "benchmark-dev-gooaq.h5"
HF_GOOAQ_GT_FILE = "allknn-benchmark-dev-gooaq.h5"


def _ensure_hf_dataset(repo_id: str, hf_filename: str, cache_dir: Path | None = None) -> Path:
    """
    Ensures a dataset file from Hugging Face Hub exists in the local cache directory.
    Uses huggingface_hub native caching with direct HTTP download fallback.
    """
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=hf_filename,
            repo_type="dataset",
        )
        path = Path(downloaded)
        if path.is_file() and path.stat().st_size > 0:
            print(f"Using cached dataset: {path}")
            return path
    except Exception as err:
        print(f"huggingface_hub check ({err}), trying fallback location...")

    if cache_dir is None:
        cache_dir = DEFAULT_CACHE_DIR
    target_path = cache_dir / hf_filename
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.is_file() and target_path.stat().st_size > 0:
        print(f"Using cached dataset: {target_path}")
        return target_path

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{hf_filename}"
    print(f"Downloading dataset from {url} to {target_path}...")

    def _progress(count, block_size, total_size):
        percent = int(count * block_size * 100 / max(total_size, 1))
        sys.stdout.write(
            f"\rDownloading dataset... {percent}% ({count * block_size / 1024 / 1024:.1f} MB / {total_size / 1024 / 1024:.1f} MB)"
        )
        sys.stdout.flush()

    urllib.request.urlretrieve(url, target_path, _progress)
    print("\nDownload complete.")
    return target_path


def ensure_small_dataset(cache_dir: Path | None = None) -> Path:
    """Ensures that benchmark-dev-wikipedia-bge-m3-small.h5 exists locally."""
    return _ensure_hf_dataset(HF_2026_REPO_ID, HF_SMALL_FILE, cache_dir)


def ensure_large_dataset(cache_dir: Path | None = None) -> Path:
    """Ensures that benchmark-dev-wikipedia-bge-m3.h5 (6.35M vectors) exists locally."""
    return _ensure_hf_dataset(HF_2026_REPO_ID, HF_LARGE_FILE, cache_dir)


def ensure_gooaq_dataset(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensures that SISAP 2025 Task 2 GOOAQ vectors and all-kNN ground truth exist locally."""
    data_path = _ensure_hf_dataset(HF_2025_REPO_ID, HF_GOOAQ_FILE, cache_dir)
    gt_path = _ensure_hf_dataset(HF_2025_REPO_ID, HF_GOOAQ_GT_FILE, cache_dir)
    return data_path, gt_path


def _read_knns_from_h5(h5_file: h5py.File) -> np.ndarray | None:
    """Reads all-kNN ground-truth indices from an open HDF5 file if present."""
    if "allknn/knns" in h5_file:
        return h5_file["allknn/knns"][:]
    if "knns" in h5_file:
        return h5_file["knns"][:]
    return None


def load_hdf5_dataset(
    file_path: str | Path,
    gt_path: str | Path | None = None,
    max_vecs: int | None = None,
    as_float16: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Loads dataset vectors and optional ground-truth knns from SISAP HDF5 file(s).
    Supports both (N, D) and transposed (D, N) layouts, as well as separate ground-truth files.
    If max_vecs is specified, ground truth is re-computed for the sub-dataset.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with h5py.File(path, "r") as f:
        if "train" not in f:
            raise KeyError(f"Expected dataset key 'train' not found in {path}. Keys found: {list(f.keys())}")

        dataset = f["train"]
        # Some SISAP HDF5 files store vectors as (dims, n_vecs) instead of (n_vecs, dims)
        is_transposed = dataset.ndim == 2 and dataset.shape[0] < dataset.shape[1] and dataset.shape[0] <= 4096
        n_total = dataset.shape[1] if is_transposed else dataset.shape[0]

        is_subset = max_vecs is not None and max_vecs < n_total
        if is_subset:
            train_data = dataset[:, :max_vecs].T if is_transposed else dataset[:max_vecs]
        else:
            train_data = dataset[:].T if is_transposed else dataset[:]

        if as_float16 and train_data.dtype != np.float16:
            train_data = train_data.astype(np.float16)
        train_data = np.ascontiguousarray(train_data)

        gt_data = None
        if not is_subset:
            if gt_path is not None:
                gt_file = Path(gt_path)
                if not gt_file.is_file():
                    raise FileNotFoundError(f"Ground-truth file not found: {gt_file}")
                with h5py.File(gt_file, "r") as gf:
                    gt_data = _read_knns_from_h5(gf)
            else:
                gt_data = _read_knns_from_h5(f)

            if gt_data is not None and gt_data.size > 0:
                if gt_data.ndim == 2 and gt_data.shape[0] < gt_data.shape[1] and gt_data.shape[1] == train_data.shape[0]:
                    gt_data = np.ascontiguousarray(gt_data.T)
                # Handle 1-based indexing in ground truth if present
                if np.min(gt_data) == 1 and np.max(gt_data) >= train_data.shape[0]:
                    gt_data = gt_data - 1
        else:
            # Recompute exact top-15 inner-product ground truth for the subset
            print(f"Recomputing subset ground truth for first {max_vecs} vectors...")
            train_data_f32 = train_data.astype(np.float32)
            sim_matrix = np.dot(train_data_f32, train_data_f32.T)
            np.fill_diagonal(sim_matrix, -np.inf)
            gt_data = np.argsort(-sim_matrix, axis=1)[:, :15]

    return train_data, gt_data


def generate_synthetic_dataset(num_vecs: int = 2000, dims: int = 1024, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates normalized synthetic vectors and exact inner-product ground truth for self-join testing.
    """
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((num_vecs, dims)).astype(np.float32)
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    data = data / norms

    # Compute exact inner product matrix for ground truth top 15
    sim_matrix = np.dot(data, data.T)
    np.fill_diagonal(sim_matrix, -np.inf)  # Exclude self
    gt_data = np.argsort(-sim_matrix, axis=1)[:, :15]

    return data, gt_data
