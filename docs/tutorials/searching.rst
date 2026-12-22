Searching
=========

This guide covers nearest neighbor search, compressed ``Searcher`` pipelines with reranking, recall calibration, label filtering, and graph exploration.

Direct Graph Search
-------------------

Query a graph directly with :meth:`~deglib.graph.DynamicExplorationGraph.search`:

.. code-block:: python

   import numpy as np
   import deglib

   dim = 128
   query = np.random.randn(dim).astype(np.float32)

   # Single query
   res = graph.search(query, k=10, eps_or_ef=0.1)
   print("Top-10 IDs:", res.indices)
   print("Distances:", res.distances)

   # Multi-threaded batch query (2D array of shape (N_queries, dim))
   queries = np.random.randn(100, dim).astype(np.float32)
   batch_res = graph.search(queries, k=10, eps_or_ef=0.1, threads=0)
   print("Batch shape:", batch_res.indices.shape)  # (100, 10)

Searcher & Two-Stage Reranking
------------------------------

For production serving, wrap the graph with :func:`deglib.searcher <deglib.search.searcher>`. It converts the graph to a compact read-only layout, tunes entry-point routing and prefetching, and optionally combines a compressed search graph with a higher-precision reranker:

.. code-block:: python

   # Build FP32 graph, then serve with 8-bit graph + auto-extracted FP16 reranker
   graph = deglib.build(data, metric="cosine")
   searcher = deglib.searcher(graph, compress="8bit", reranker=True)

   # Fetch 1.5 * k candidates from the 8-bit graph and re-score with FP16
   res = searcher.search(
       query,
       k=10,
       eps_or_ef=0.1,
       rerank_factor=1.5,
       return_distances=True,
   )

If your graph is already quantized (so FP32 vectors aren't stored inside it), attach a reranker from external vectors via :func:`deglib.reranker_with_data <deglib.search.reranker_with_data>`:

.. code-block:: python

   reranker = deglib.reranker_with_data(quantized_graph, data, compress="16bit")
   searcher = deglib.searcher(quantized_graph, reranker=reranker)

Controlling Speed vs. Recall
----------------------------

``eps_or_ef`` controls the speed vs. recall trade-off — higher values find more true neighbors but take longer:

- **``< 1.0`` (``eps`` mode, recommended default):** Stops searching once nearby neighbors aren't close enough to the current k-th best result (relative margin ``eps``). Adapts automatically to the data. Start with ``0.1``; lower (``0.0``–``0.05``) is faster, higher (``0.2``–``0.3``) gives higher recall.
- **``>= 1.0`` (``ef`` mode):** Always keeps the ``ef`` best candidates while searching. Gives more predictable latency per query (e.g. ``64``, ``128``, ``200``).

Automatic Calibration (``RecallTable`` & ``ParetoLine``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instead of guessing ``eps_or_ef`` and ``rerank_factor``, calibrate directly on the graph or searcher using self-sampled queries:

.. code-block:: python

   # Pick the fastest (eps_or_ef, rerank_factor) for a target recall@10
   pareto = searcher.to_pareto_line(k=10)
   eps_or_ef, rerank_factor = pareto.param_for(target_recall=0.95)
   res = searcher.search(query, k=10, eps_or_ef=eps_or_ef, rerank_factor=rerank_factor)

Filtering
---------

Restrict search (on :class:`~deglib.search.Searcher`, :class:`~deglib.graph.DynamicExplorationGraph`, or :func:`~deglib.search.rerank`) to a subset of allowed external labels using :class:`~deglib.search.Filter`:

.. code-block:: python

   from deglib.search import Filter

   allowed_ids = np.array([5, 12, 42, 108, 500], dtype=np.int32)
   search_filter = Filter(allowed_ids, max_value=graph.size())

   res = searcher.search(query, k=5, eps_or_ef=0.1, filter_labels=search_filter, return_distances=True)
   print("Filtered IDs:", res.indices)

Single queries return only the matches found (``len <= k``); 2D batch queries pad missing slots with ``UINT32_MAX`` / ``NaN``.

Graph Exploration & Neighbor Lookups
------------------------------------

Explore the neighborhood of existing indexed vertices without passing a query vector using :meth:`~deglib.graph.DynamicExplorationGraph.explore`:

.. code-block:: python

   # Explore starting from vertex label 42
   exp = graph.explore(entry_external_label=42, k=10, eps_or_ef=0.1, include_entry=False)
   print("Explored neighbors:", exp.indices)

   # Batch exploration across multiple entry labels
   entry_ids = np.array([42, 100, 250], dtype=np.uint32)
   batch_exp = graph.explore(entry_ids, k=10, eps_or_ef=0.1, threads=0)

   # Direct outgoing edges (single vertex -> list[int], batch -> 2D uint32 array)
   neighbors = graph.get_neighbors(42)
   batch_edges = graph.get_neighbors(entry_ids, threads=2)

   # Check directed reachability between vertices
   path, distances = graph.has_path(from_external_labels=[42], to_external_label=100)

Standalone Re-Ranking
---------------------

To re-score an arbitrary pool of candidate indices outside of :class:`~deglib.search.Searcher`, use :func:`deglib.search.rerank`:

.. code-block:: python

   top_indices, top_distances = deglib.search.rerank(
       metric=deglib.Metric.FP32_L2,
       queries=queries[:10],
       candidate_indices=candidate_pool,
       base_vectors=data,
       k_top=10,
       return_distances=True,
   )
