API Reference
=============

Complete Python API reference for the ``deglib`` package.

High-Level Entry Points (``deglib.*``)
--------------------------------------

The most common functions and classes are re-exported directly on the top-level ``deglib`` module:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Top-Level Symbol
     - Purpose
   * - :func:`deglib.build <deglib.builder.build>`
     - Build a search graph directly from a 2D NumPy array.
   * - :func:`deglib.compress <deglib.graph.compress>`
     - Compress an FP32/FP16 graph to 16/8/4/2-bit.
   * - :func:`deglib.searcher <deglib.search.searcher>`
     - Wrap a graph in an optimized read-only ``Searcher`` (optional compression + reranker).
   * - :func:`deglib.reranker <deglib.search.reranker>` / :func:`deglib.reranker_with_data <deglib.search.reranker_with_data>`
     - Build a standalone candidate reranker from a graph or external vectors.
   * - :func:`deglib.load_graph <deglib.graph.load_readonly_graph>`
     - Load a saved ``.deg`` file as a read-only graph.
   * - :func:`deglib.presort <deglib.optimization.presort>`
     - 1D FLAS spatial pre-sorting of dataset vectors.

.. toctree::
   :maxdepth: 2
   :caption: Modules:

   graph
   builder
   distances
   transformation
   search
   analysis
   optimization
   tuning
   cpu
