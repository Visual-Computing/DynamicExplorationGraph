Dynamic Exploration Graph Documentation
=======================================

**deglib** is a fast graph-based library for approximate nearest neighbor search (ANNS), dynamic index updates, and exploratory graph search — backed by header-only C++20 with SIMD acceleration and native Python bindings.

- **New to ``deglib``?** Start with :doc:`tutorials/installation` and the 2-minute :doc:`tutorials/quickstart`.
- **Building & compressing indices:** See :doc:`tutorials/building_graphs` (high-level metrics, 16/8/4/2-bit compression, and incremental updates).
- **Serving & tuning queries:** See :doc:`tutorials/searching` (``Searcher``, two-stage reranking, automatic recall calibration, filtering, and graph exploration).
- **Looking up exact signatures:** Jump straight to the :doc:`api/index`.

.. image:: https://raw.githubusercontent.com/Visual-Computing/DynamicExplorationGraph/main/figures/anns_qps_vs_recall.jpg
   :alt: ANNS QPS vs Recall performance plot

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   tutorials/installation
   tutorials/quickstart

.. toctree::
   :maxdepth: 2
   :caption: User Guides

   tutorials/building_graphs
   tutorials/searching

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index
