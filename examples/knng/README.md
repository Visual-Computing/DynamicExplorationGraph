# k-Nearest Neighbor Graph (k-NNG) Construction Example

This example demonstrates how to build a **k-Nearest Neighbor Graph (k-NNG)** using **Dynamic Exploration Graph (DEG)** based on Task 1 from the **SISAP 2026 Indexing Challenge**.

> [!NOTE]
> All runtime and throughput results published in our papers were evaluated using the native C++ implementation (`cpp/`). Due to language bindings and runtime dynamics, Python executions may have a small overhead.

## Problem & Approach

Given $N$ high-dimensional vectors, the goal of k-NNG construction (self-join) is to compute the top-$K$ ($K=15$) nearest neighbors for every vector in the dataset.

The approach demonstrates **Mode 4 (`evp-rerank`)**, which achieves state-of-the-art trade-offs between construction speed and neighbor recall ($\ge 88\%$):

1. **EVP Quantization & DEG Construction**: Feature vectors are automatically quantized to compact sparse EVP-bit representations and indexed in a `DynamicExplorationGraph` with `Metric.EVP_InnerProduct` via `deglib.build(..., metric=Metric.EVP_InnerProduct, threads=threads)`.
2. **DEG Exploration**: Exploration for vertex $i$ walks the DEG graph neighborhood using fast EVP bit-level inner product distances to collect candidates (`evpK = 50`).
3. **FP16 Candidate Reranking**: Candidate sets are reranked with exact half-precision inner-product distances via `deglib.search.Reranker(Metric.FP16_InnerProduct, train_vectors, threads=threads)` to produce final $k$-nearest neighbor edges.

## Prerequisites: Building the Python Library (`deglib`)

The `deglib` Python library contains C++ pybind11 bindings (`deglib_cpp`). 

Since `pyproject.toml` references `deglib` locally (`path = "../../python"`), running `uv sync` automatically copies the C++ sources from `cpp/`, invokes CMake, and compiles/installs the latest `deglib` C++ bindings into the local environment:

```bash
# Install dependencies & compile latest deglib C++ bindings
uv sync

# If C++ code or pybind11 bindings were modified, force rebuilding the extension:
uv sync --reinstall-package deglib
```

> **Note:** A C++ compiler (MSVC on Windows, GCC/Clang on Linux/macOS) and CMake must be available in your system `PATH`. `setup.py` handles copying C++ files, running CMake, and compiling the extension during the `uv sync` step.

## Running the Benchmark with `uv`

### 1. Run Benchmark (small Wikipedia BGE-M3 dataset, ~10K vectors)

```bash
uv run main.py
```

*The script automatically downloads `benchmark-dev-wikipedia-bge-m3-small.h5` from Hugging Face Hub if not cached locally.*


## Command-Line Options

- `--dataset`: Path to HDF5 dataset file or `"small"` / `"large"` / `"gooaq"` (SISAP 2025 Task 2, 3M × 384).
- `--gt`: Optional path to separate HDF5 ground-truth file.
- `--fp16`: Cast loaded vectors to `float16` to reduce RAM usage (automatic for `"gooaq"`).
- `--k-graph`: Graph degree per vertex 
- `--k-ext`: Builder search size (extension) parameter 
- `--max-dist`: Maximum distance calculation budget per query 
- `--evpK`: Number of candidate vertices retrieved before FP16 reranking 
- `--prune-worst`: Number of worst neighbors to replace with self-loops 
- `--threads`: Number of parallel execution threads
- `--output-plot`: Save execution time breakdown chart to a file.
- `--no-show`: Disable GUI plot display.
