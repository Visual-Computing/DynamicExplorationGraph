import os
import re
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from tqdm import tqdm

SIFT1M_URL = "https://static.visual-computing.com/paper/DEG/sift.tar.gz"
PAPER_GDRIVE_ID = "1t4b93_1Viuudzd5D3I6_9_9Guwm1vmTn"

LAION_BASE_URL = "https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings"
LAION_IMG_EMB_URL = f"{LAION_BASE_URL}/img_emb/img_emb_1.npy"
LAION_META_URL = f"{LAION_BASE_URL}/metadata/metadata_1.parquet"


def get_default_cache_dir() -> Path:
    """Returns the default cache directory, honoring DEG_DATA_PATH if set."""
    env_path = os.environ.get("DEG_DATA_PATH")
    if env_path:
        return Path(env_path)
    return Path.home() / ".cache" / "deg_datasets"


def read_fvecs(path: Path, max_n: int = 0) -> np.ndarray:
    """Reads an .fvecs file into a contiguous float32 array of shape (N, D)."""
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"Empty fvecs file: {path}")
    dim = int(raw[0])
    if dim <= 0 or dim > 100000:
        raise ValueError(f"Invalid vector dimension {dim} in {path}")
    row_len = dim + 1
    if raw.size % row_len != 0:
        raise ValueError(f"Corrupt fvecs file {path}: size {raw.size} not divisible by {row_len}")
    n = raw.size // row_len
    if 0 < max_n < n:
        n = max_n
    mat = raw[: n * row_len].reshape(n, row_len)
    return np.ascontiguousarray(mat[:, 1:].view(np.float32))


def _download_with_progress(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}...", flush=True)

    with tqdm(unit="B", unit_scale=True, unit_divisor=1024, miniters=1, desc=dest.name) as pbar:
        def _hook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                pbar.total = total_size
            pbar.update(block_size)

        urllib.request.urlretrieve(url, tmp, reporthook=_hook)
    tmp.replace(dest)


def _find_fvecs_pair(folder: Path, prefixes: Tuple[str, ...]) -> Tuple[Path, Path] | None:
    """Checks a directory for `<prefix>_base.fvecs` and `<prefix>_query.fvecs`."""
    for prefix in prefixes:
        b = folder / f"{prefix}_base.fvecs"
        q = folder / f"{prefix}_query.fvecs"
        if b.is_file() and q.is_file():
            return b, q
    return None


def ensure_sift1m(cache_dir: Path, data_dir: Path | None = None) -> Tuple[Path, Path, Path]:
    """
    Ensures SIFT1M base and query `.fvecs` are available, checking existing
    `sift/` and `sift1m/` layouts before downloading. Returns `(base_path, query_path, dataset_dir)`.
    """
    prefixes = ("sift", "sift1m")
    if data_dir is not None:
        pair = _find_fvecs_pair(data_dir, prefixes)
        if pair is not None:
            return pair[0], pair[1], data_dir
        raise FileNotFoundError(f"Could not find sift_base.fvecs / sift1m_base.fvecs in '{data_dir}'.")

    candidates = [
        (cache_dir / "sift1m" / "sift1m", cache_dir / "sift1m"),
        (cache_dir / "sift1m", cache_dir / "sift1m"),
        (cache_dir / "sift", cache_dir / "sift"),
        (Path.home() / ".cache" / "deg_datasets" / "sift", cache_dir / "sift"),
    ]
    for search_dir, ds_dir in candidates:
        if search_dir.is_dir():
            pair = _find_fvecs_pair(search_dir, prefixes)
            if pair is not None:
                return pair[0], pair[1], ds_dir

    archive_path = cache_dir / "sift.tar.gz"
    if not archive_path.exists():
        alt_archive = cache_dir / "sift1m" / "sift.tar.gz"
        if alt_archive.is_file():
            archive_path = alt_archive
        else:
            _download_with_progress(SIFT1M_URL, archive_path)

    print(f"Extracting {archive_path} -> {cache_dir}...", flush=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=cache_dir)

    for search_dir, ds_dir in candidates:
        if search_dir.is_dir():
            pair = _find_fvecs_pair(search_dir, prefixes)
            if pair is not None:
                return pair[0], pair[1], ds_dir

    raise FileNotFoundError(f"Extracted {archive_path}, but SIFT1M .fvecs files were not found.")


def ensure_paper(cache_dir: Path, data_dir: Path | None = None) -> Tuple[Path, Path, Path]:
    """
    Ensures the NHQ Paper dataset (~2.03M, 200-d, 10K queries) is available.
    Downloads `paper.tar.gz` from Google Drive (YujianFu97/NHQ) if needed.
    """
    prefixes = ("paper", "paper_new")
    if data_dir is not None:
        pair = _find_fvecs_pair(data_dir, prefixes)
        if pair is not None:
            return pair[0], pair[1], data_dir
        raise FileNotFoundError(f"Could not find paper_base.fvecs and paper_query.fvecs in '{data_dir}'.")

    paper_dir = cache_dir / "paper"
    candidates = [paper_dir, paper_dir / "paper", cache_dir / "paper" / "data"]
    for search_dir in candidates:
        if search_dir.is_dir():
            pair = _find_fvecs_pair(search_dir, prefixes)
            if pair is not None:
                return pair[0], pair[1], paper_dir

    paper_dir.mkdir(parents=True, exist_ok=True)
    archive_path = paper_dir / "paper.tar.gz"
    if not archive_path.is_file():
        import gdown

        print(f"Downloading NHQ Paper dataset (1.41 GB) -> {archive_path}...", flush=True)
        gdown.download(id=PAPER_GDRIVE_ID, output=str(archive_path), quiet=False)

    print(f"Extracting {archive_path} -> {paper_dir}...", flush=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=paper_dir)

    # Search extracted tree for *base*.fvecs and *query*.fvecs
    base_matches = sorted(paper_dir.rglob("*base*.fvecs"))
    query_matches = sorted(paper_dir.rglob("*query*.fvecs"))
    if base_matches and query_matches:
        return base_matches[0], query_matches[0], paper_dir

    raise FileNotFoundError(f"Extracted {archive_path}, but base/query .fvecs files were not found in {paper_dir}.")


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def ensure_laion_regex(cache_dir: Path, data_dir: Path | None = None) -> Tuple[Path, Path, Path]:
    """
    Ensures LAION-400M shard #1 (`img_emb_1.npy`, `metadata_1.parquet`) is available,
    downloading from `deploy.laion.ai` if needed.
    """
    laion_dir = data_dir if data_dir is not None else (cache_dir / "laion-acorn")
    laion_dir.mkdir(parents=True, exist_ok=True)

    img_path = laion_dir / "img_emb_1.npy"
    meta_path = laion_dir / "metadata_1.parquet"

    for url, path in ((LAION_IMG_EMB_URL, img_path), (LAION_META_URL, meta_path)):
        if not path.is_file():
            if data_dir is not None:
                raise FileNotFoundError(f"Missing LAION file '{path}' in --data-dir.")
            _download_with_progress(url, path)

    return img_path, meta_path, laion_dir


def _build_laion_regex_workload(
    img_mmap: np.ndarray,
    meta_path: Path,
    acorn_dir: Path,
    n_base: int,
    n_query: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepares the ACORN Fig. 8(c) LAION-1M regex workload:
      - `base_vecs`: normalized `(n_base, 512)` float32
      - `query_vecs`: `(n_query, 512)` float32 sampled from `base_vecs`
      - `pat_masks`: `(n_patterns, n_base)` uint8 regex match masks (~0.056 avg selectivity)
      - `query_meta`: `(n_query,)` int32 pattern index per query
    """
    cache_file = acorn_dir / f"laion_regex_N{n_base}_nq{n_query}.npz"
    base_vecs = _normalize_rows(np.array(img_mmap[:n_base], dtype=np.float32))
    rng = np.random.default_rng(42)
    q_indices = rng.choice(n_base, size=n_query, replace=False)
    query_vecs = np.ascontiguousarray(base_vecs[q_indices], dtype=np.float32)

    if cache_file.is_file():
        data = np.load(cache_file)
        return base_vecs, query_vecs, data["pat_masks"], data["query_meta"]

    import pyarrow.parquet as pq

    print(f"Preparing LAION-1M regex workload (N={n_base:,}, nq={n_query:,})...", flush=True)
    table = pq.read_table(meta_path, columns=["TEXT"])
    captions = [str(c or "") for c in table["TEXT"].to_pylist()[:n_base]]

    # Build candidate regex patterns from frequent caption tokens & numeric prefixes (ACORN Section 7.1.2)
    word_counts: dict[str, int] = {}
    sample_n = min(50_000, n_base)
    for cap in captions[:sample_n]:
        for w in re.findall(r"[A-Za-z]{3,8}", cap):
            wl = w.lower()
            word_counts[wl] = word_counts.get(wl, 0) + 1

    patterns: list[re.Pattern[str]] = [
        re.compile(r"^[0-9]"),
        re.compile(r"\b[0-9]{4}\b"),
    ]
    for w, cnt in sorted(word_counts.items(), key=lambda kv: -kv[1]):
        freq = cnt / sample_n
        if 0.01 <= freq <= 0.15 and len(w) <= 8:
            patterns.append(re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE))
        if len(patterns) >= 200:
            break

    if len(patterns) < 10:
        patterns.extend([re.compile(r"\bthe\b", re.IGNORECASE), re.compile(r"\band\b", re.IGNORECASE)])

    pat_list: list[np.ndarray] = []
    for pat in tqdm(patterns, desc="Evaluating regexes"):
        m = np.fromiter((1 if pat.search(c) else 0 for c in captions), dtype=np.uint8, count=n_base)
        if m.sum() >= 10:
            pat_list.append(m)

    pat_masks = np.vstack(pat_list)
    query_meta = rng.integers(0, len(pat_masks), size=n_query, dtype=np.int32)
    avg_sel = float(pat_masks[query_meta].mean())
    print(f"LAION regex avg selectivity = {avg_sel:.4f} ({len(pat_masks)} patterns)", flush=True)

    np.savez(cache_file, pat_masks=pat_masks, query_meta=query_meta)
    return base_vecs, query_vecs, pat_masks, query_meta


def generate_metadata(n: int, gamma: int, seed: int) -> np.ndarray:
    """Generates uniform integer attribute labels in [1, gamma]."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, gamma + 1, size=n, dtype=np.int32)


def compute_filtered_ground_truth(
    base_vecs: np.ndarray,
    query_vecs: np.ndarray,
    base_meta: np.ndarray,
    query_meta: np.ndarray,
    top_k: int,
    gamma: int,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    Computes exact filtered top-k ground truth indices (shape `(nq, top_k)`).
    Supports 1D single-attribute (`1..gamma`) and 2D pattern-mask `(n_patterns, n_base)` (`0..gamma-1`),
    and both `euclidean` (L2) and `ip` (inner product) metrics.
    """
    n_query = len(query_vecs)
    gt = np.full((n_query, top_k), -1, dtype=np.int64)
    is_l2 = metric.lower().strip() in ("euclidean", "l2")
    is_mask_matrix = base_meta.ndim == 2

    if is_l2:
        base_sq = np.einsum("ij,ij->i", base_vecs, base_vecs)
        query_sq = np.einsum("ij,ij->i", query_vecs, query_vecs)

    attr_values = range(gamma) if is_mask_matrix else range(1, gamma + 1)
    for attr in attr_values:
        b_idx = np.flatnonzero(base_meta[attr]) if is_mask_matrix else np.flatnonzero(base_meta == attr)
        q_idx = np.flatnonzero(query_meta == attr)
        if b_idx.size == 0 or q_idx.size == 0:
            continue

        b_sub = base_vecs[b_idx]
        b_sq = base_sq[b_idx] if is_l2 else None
        k_eff = min(top_k, b_idx.size)

        chunk_size = 256
        for start in range(0, q_idx.size, chunk_size):
            q_chunk_idx = q_idx[start : start + chunk_size]
            q_sub = query_vecs[q_chunk_idx]
            if is_l2:
                q_sq = query_sq[q_chunk_idx][:, None]
                dists = q_sq + b_sq[None, :] - 2.0 * (q_sub @ b_sub.T)
            else:
                # Minimize negative inner product
                dists = -(q_sub @ b_sub.T)

            if k_eff < b_idx.size:
                part = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
                part_dists = np.take_along_axis(dists, part, axis=1)
                order = np.argsort(part_dists, axis=1)
                local_top = np.take_along_axis(part, order, axis=1)
            else:
                local_top = np.argsort(dists, axis=1)[:, :k_eff]
            gt[q_chunk_idx, :k_eff] = b_idx[local_top]

    return gt


def load_acorn_dataset(
    dataset_key: str,
    cache_dir: Path,
    gamma: int = 12,
    top_k: int = 10,
    max_n: int = 0,
    max_nq: int = 0,
    data_dir: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Loads `sift1m`, `paper` (NHQ), `laion`, or `synthetic`, generates/loads metadata,
    and loads or computes exact filtered top-k ground truth.
    """
    key = dataset_key.lower().strip()
    metric = "euclidean"

    if key == "synthetic":
        n_base = max_n if max_n > 0 else 50_000
        n_query = max_nq if max_nq > 0 else 1_000
        dims = 128
        print(f"Generating synthetic {dims}-d uniform dataset: N={n_base:,}, nq={n_query:,}...", flush=True)
        rng = np.random.default_rng(42)
        base_vecs = np.ascontiguousarray(rng.random((n_base, dims), dtype=np.float32))
        query_vecs = np.ascontiguousarray(rng.random((n_query, dims), dtype=np.float32))
        dataset_name = f"Synthetic-128D (N={n_base:,})"
        dataset_dir = cache_dir / f"acorn_synthetic_{n_base}_{n_query}"
        ds_key_norm = "synthetic"
        base_meta = generate_metadata(n_base, gamma=gamma, seed=0)
        query_meta = generate_metadata(n_query, gamma=gamma, seed=1)

    elif key in ("sift", "sift1m"):
        base_path, query_path, dataset_dir = ensure_sift1m(cache_dir, data_dir=data_dir)
        t0 = time.perf_counter()
        base_vecs = read_fvecs(base_path, max_n=max_n)
        query_vecs = read_fvecs(query_path, max_n=max_nq)
        n_base, dims = base_vecs.shape
        n_query = query_vecs.shape[0]
        print(
            f"Loaded SIFT1M from {base_path.parent}: N={n_base:,}, nq={n_query:,}, d={dims} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        dataset_name = "SIFT1M" if n_base == 1_000_000 else f"SIFT1M (N={n_base:,})"
        ds_key_norm = "sift1m"
        base_meta = generate_metadata(n_base, gamma=gamma, seed=0)
        query_meta = generate_metadata(n_query, gamma=gamma, seed=1)

    elif key == "paper":
        base_path, query_path, dataset_dir = ensure_paper(cache_dir, data_dir=data_dir)
        t0 = time.perf_counter()
        base_vecs = read_fvecs(base_path, max_n=max_n)
        query_vecs = read_fvecs(query_path, max_n=max_nq)
        n_base, dims = base_vecs.shape
        n_query = query_vecs.shape[0]
        print(
            f"Loaded Paper (NHQ) from {base_path.parent}: N={n_base:,}, nq={n_query:,}, d={dims} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        dataset_name = "Paper (NHQ)" if max_n == 0 else f"Paper (NHQ, N={n_base:,})"
        ds_key_norm = "paper"
        base_meta = generate_metadata(n_base, gamma=gamma, seed=0)
        query_meta = generate_metadata(n_query, gamma=gamma, seed=1)

    elif key == "laion":
        img_path, meta_path, dataset_dir = ensure_laion_regex(cache_dir, data_dir=data_dir)
        t0 = time.perf_counter()
        img_mmap = np.load(img_path, mmap_mode="r")
        n_base = min(max_n, len(img_mmap)) if max_n > 0 else len(img_mmap)
        n_query = min(max_nq if max_nq > 0 else 1_000, n_base)
        acorn_dir = dataset_dir / "acorn"
        acorn_dir.mkdir(parents=True, exist_ok=True)
        base_vecs, query_vecs, base_meta, query_meta = _build_laion_regex_workload(
            img_mmap, meta_path, acorn_dir, n_base, n_query
        )
        dims = base_vecs.shape[1]
        metric = "euclidean"
        gamma = len(base_meta)  # number of unique regex patterns
        print(
            f"Loaded LAION from {dataset_dir}: N={n_base:,}, nq={n_query:,}, d={dims} in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        dataset_name = "LAION-1M" if n_base >= 900_000 else f"LAION (N={n_base:,})"
        ds_key_norm = "laion"

    else:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Supported: 'sift1m', 'paper', 'laion', 'synthetic'.")

    acorn_dir = dataset_dir / "acorn"
    acorn_dir.mkdir(parents=True, exist_ok=True)
    gt_cache = acorn_dir / f"filtered_gt_N{n_base}_nq{n_query}_k{top_k}_gamma{gamma}.npy"

    if gt_cache.exists():
        print(f"Loading cached filtered ground truth from {gt_cache}...", flush=True)
        gt_ids = np.load(gt_cache)
    else:
        print(f"Computing exact filtered ground truth (k={top_k}, gamma={gamma}, metric={metric})...", flush=True)
        t_gt = time.perf_counter()
        gt_ids = compute_filtered_ground_truth(
            base_vecs, query_vecs, base_meta, query_meta, top_k=top_k, gamma=gamma, metric=metric
        )
        np.save(gt_cache, gt_ids)
        print(f"Ground truth ready in {time.perf_counter() - t_gt:.2f}s (cached to {gt_cache})", flush=True)

    meta_info: Dict[str, Any] = {
        "name": dataset_name,
        "key": ds_key_norm,
        "metric": metric,
        "dim": dims,
        "n_base": n_base,
        "n_query": n_query,
        "gamma": gamma,
        "selectivity": float(base_meta[query_meta].mean()) if base_meta.ndim == 2 else (1.0 / gamma),
        "top_k": top_k,
        "dataset_dir": dataset_dir,
        "acorn_dir": acorn_dir,
    }
    return base_vecs, query_vecs, base_meta, query_meta, gt_ids, meta_info
