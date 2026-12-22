<h1 align="center">Dynamic Exploration Graph (DEG)</h1>
<div align="center">
Approximate nearest neighbor and exploratory graph search library with dynamic updates and built-in vector compression (<a href="https://doi.org/10.1007/978-981-96-2054-8_25">MMM '25</a>, <a href="https://doi.org/10.1145/3652583.3658117">ICMR '24</a>).
</div>
<br/>

<div align="center">
    <a href="https://github.com/Visual-Computing/DynamicExplorationGraph/actions/workflows/cpp-ci.yml"><img src="https://github.com/Visual-Computing/DynamicExplorationGraph/actions/workflows/cpp-ci.yml/badge.svg" alt="CI Build & Tests" /></a>
    <a href="https://link.springer.com/chapter/10.1007/978-981-96-2054-8_25"><img src="https://img.shields.io/badge/Paper-MMM%20'25-salmon" alt="Paper" /></a>
    <a href="https://dynamic-exploration-graph.readthedocs.io/"><img src="https://img.shields.io/badge/docs-ReadTheDocs-blue.svg" alt="Documentation" /></a>
    <a href="https://pypi.org/project/deglib/"><img src="https://img.shields.io/pypi/v/deglib?color=blue" alt="PyPI" /></a>
    <a href="https://github.com/Visual-Computing/DynamicExplorationGraph/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Visual-Computing/DynamicExplorationGraph" alt="License" /></a>
    <a href="https://github.com/Visual-Computing/DynamicExplorationGraph/stargazers"><img src="https://img.shields.io/github/stars/Visual-Computing/DynamicExplorationGraph" alt="GitHub stars" /></a>
</div>

---

- **Header-only C++20 & Python (`deglib`)**: Zero external runtime dependencies in C++; native Python bindings via `nanobind`
- **Dynamic index updates**: Insert and delete vectors incrementally with continuous edge optimization, without rebuilding the index
- **Multi-threaded & SIMD-accelerated**: Parallel batch construction and batch queries using AVX2, AVX-512, and VNNI kernels with runtime dispatch
- **Built-in compression & reranking**: Supports Euclidean (L2), Cosine, Inner Product (MIPS), and L1 distances with automatic 16/8/4/2-bit quantization and two-stage reranking
- **Exploratory graph search**: Query with unseen vectors (`search`), filter by allowed IDs, or navigate directly from indexed items (`explore`, `get_neighbors`, `has_path`)

---

## Getting Started

### Python

```bash
pip install deglib
```

```python
import numpy as np
import deglib

data = np.random.randn(10_000, 128).astype(np.float32)
query = np.random.randn(128).astype(np.float32)

# 1. Build a search graph (metric: "l2", "cosine", "normalized", or "ip")
graph = deglib.build(data, metric="l2")

# 2. Search top-10 nearest neighbors (higher eps_or_ef = better recall, slower)
res = graph.search(query, k=10, eps_or_ef=0.1)
print("IDs:", res.indices)
print("Distances:", res.distances)

# 3. Optional: compress to 8-bit and auto-extract an FP16 reranker for serving
searcher = deglib.searcher(graph, compress="8bit", reranker=True)
res = searcher.search(query, k=10, eps_or_ef=0.1, rerank_factor=1.5, return_distances=True)

# 4. Save and reload
graph.save_graph("index.deg")
loaded = deglib.load_graph("index.deg")
```

See the [Python README](python/README.md), [Python API Reference](python/API.md), [examples/](examples/), or the [Official Documentation](https://dynamic-exploration-graph.readthedocs.io/).

---

### C++

`deglib` is header-only C++20 — add `cpp/deglib/include` to your include path:

```cpp
#include <deglib/deglib.h>
#include <iostream>
#include <random>
#include <vector>

int main() {
    const uint32_t num_vectors = 10'000;
    const uint32_t dims = 128;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> dataset(num_vectors * dims);
    for (auto& val : dataset) val = dist(rng);

    auto graph = deglib::build_from_data(
        std::span<const float>(dataset),
        dims,
        /*labels=*/{},
        /*edges_per_vertex=*/32,
        deglib::distances::Metric::FP32_L2
    );

    std::vector<float> query(dims);
    for (auto& val : query) val = dist(rng);

    auto results = graph.search(std::span<const float>(query), /*k=*/10, /*eps=*/0.1f);
    for (size_t i = 0; i < results.size(); ++i) {
        std::cout << "Label: " << results.indices[i]
                  << " | Distance: " << results.distances[i] << "\n";
    }
}
```

See the [C++ README](cpp/readme.md) and [C++ API Reference](cpp/API.md) for CMake presets, benchmarks, and incremental construction.

---

## Repository Structure

```text
DynamicExplorationGraph/
├── cpp/          # C++20 header-only library, CMake presets, tests & benchmarks
├── python/       # Python bindings (deglib), pytest suite & wheel build config
├── examples/     # Runnable Python examples (acorn, graph_2d, knng, mips, static_data, vibe, dynamic_data, sliding_window)
├── java/         # Java implementation & benchmarks
└── docs/         # Sphinx / ReadTheDocs documentation
```

---

## Performance

**Approximate Nearest Neighbor Search (ANNS)**: Querying unindexed vectors across different `eps` values.
<img src="figures/anns_qps_vs_recall.jpg" alt="ANNS QPS vs Recall" />

**Exploratory Search (Indexed Queries)**: Navigating from existing indexed vertices to discover neighbor clusters.
<img src="figures/exploration_qps_vs_recall.jpg" alt="Exploration QPS vs Recall" />

---

## Datasets & Pre-built Graphs

The following standard datasets and pre-built graph files are used in [cpp/bench/](cpp/bench/) and [examples/](examples/):

| Dataset | Dimension | Base Vectors | Query Vectors | Pre-built Graph | Reference |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SIFT1M** | 128 | 1,000,000 | 10,000 | [sift_128D_L2_DEG30.deg](https://static.visual-computing.com/paper/DEG/sift_128D_L2_DEG30.zip) | [Texmex](http://corpus-texmex.irisa.fr/) |
| **DEEP1M** | 96 | 1,000,000 | 10,000 | [deep1m_96D_L2_DEG30.deg](https://static.visual-computing.com/paper/DEG/deep1m_96D_L2_DEG30.zip) | [PPUDA](https://github.com/facebookresearch/ppuda) |
| **GloVe-100** | 100 | 1,183,514 | 10,000 | [glove_100D_L2_DEG30.deg](https://static.visual-computing.com/paper/DEG/glove_100D_L2_DEG30.zip) | [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) |
| **Audio** | 192 | 53,387 | 200 | *Auto-generated* | [Princeton CASS](https://www.cs.princeton.edu/cass/) |
| **Enron** | 1,369 | 94,987 | 200 | *Auto-generated* | [CMU Enron](https://www.cs.cmu.edu/~enron/) |

> [!NOTE]
> When running [cpp/bench/](cpp/bench/) or Python [examples/](examples/), datasets are automatically downloaded and prepared on first run.

---

## Citation

If you use this library in an academic context, please cite our papers:

> Hezel, N., Barthel, K.U., Schilling, B., Schall, K., Jung, K. Dynamic Exploration Graph: A Novel Approach for Efficient Nearest Neighbor Search in Evolving Multimedia Datasets. MultiMedia Modeling (MMM 2025): 333–347.

```bibtex
@inproceedings{Hezel2025,
  author    = {Hezel, Nico and Barthel, Kai Uwe and Schilling, Bruno and Schall, Konstantin and Jung, Klaus},
  title     = {Dynamic Exploration Graph: A Novel Approach for Efficient Nearest Neighbor Search in Evolving Multimedia Datasets},
  booktitle = {MultiMedia Modeling},
  publisher = {Springer Nature},
  pages     = {333--347},
  isbn      = {978-981-96-2054-8},
  year      = {2025}
}
```

> Hezel, N., Barthel, K.U., Schall, K., Jung, K. An Exploration Graph with Continuous Refinement for Efficient Multimedia Retrieval. Proceedings of the 2024 International Conference on Multimedia Retrieval (ICMR '24): 657–665.

```bibtex
@inproceedings{Hezel2024,
  author    = {Hezel, Nico and Barthel, Kai Uwe and Schall, Konstantin and Jung, Klaus},
  title     = {An Exploration Graph with Continuous Refinement for Efficient Multimedia Retrieval},
  booktitle = {Proceedings of the 2024 International Conference on Multimedia Retrieval},
  publisher = {Association for Computing Machinery},
  pages     = {657--665},
  isbn      = {9798400706196},
  doi       = {10.1145/3652583.3658117},
  series    = {ICMR '24},
  year      = {2024}
}
```

---

## License

DEG is available under the [MIT License](LICENSE).
