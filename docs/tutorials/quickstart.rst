Quickstart
==========

Build an Exploration Graph, query nearest neighbors, compress for serving, and save to disk in under two minutes.

Complete Example
----------------

.. code-block:: python

   import numpy as np
   import deglib

   # 1. Generate sample feature vectors (10,000 vectors of 128 dimensions)
   num_samples, dim = 10_000, 128
   data = np.random.randn(num_samples, dim).astype(np.float32)

   # 2. Build the graph (metric: "l2", "cosine", "normalized", or "ip")
   graph = deglib.build(
       data,
       metric="l2",
       edges_per_vertex=32,
       extend_eps=0.1,
   )
   print(f"Graph built with {graph.size()} vertices.")

   # 3. Query the index for the 10 nearest neighbors
   query = np.random.randn(dim).astype(np.float32)
   res = graph.search(query, k=10, eps_or_ef=0.1)
   print("Top-10 IDs:", res.indices)
   print("Distances:", res.distances)

   # 4. Wrap in a compressed Searcher with automatic FP16 reranking
   searcher = deglib.searcher(graph, compress="8bit", reranker=True)
   res = searcher.search(query, k=10, eps_or_ef=0.1, rerank_factor=1.5, return_distances=True)

   # 5. Save and reload as a compact read-only graph
   graph.save_graph("my_graph.deg")
   loaded_graph = deglib.load_graph("my_graph.deg")

Batch Querying
--------------

Pass a 2D NumPy array to search multiple queries in parallel:

.. code-block:: python

   queries = np.random.randn(100, dim).astype(np.float32)
   batch_res = graph.search(queries, k=10, eps_or_ef=0.1, threads=0)

   # Result shapes: (100, 10)
   print("Batch result shape:", batch_res.indices.shape)

Understanding the ``eps_or_ef`` Parameter
-----------------------------------------

The ``eps_or_ef`` parameter controls the speed vs. recall trade-off — higher values find more true neighbors but take longer:

- **``< 1.0`` (``eps`` mode, recommended default):** Stops searching once nearby neighbors aren't close enough to the current k-th best result (relative margin ``eps``). Adapts automatically to the data. Start with ``0.1``; lower (``0.0``–``0.05``) is faster, higher (``0.2``–``0.3``) gives higher recall.
- **``>= 1.0`` (``ef`` mode):** Always keeps the ``ef`` best candidates while searching. Gives more predictable latency per query (e.g. ``64``, ``128``, ``200``).

Next Steps
----------

- Learn about metrics, compression, and dynamic updates in :doc:`building_graphs`.
- Explore ``Searcher``, reranking, calibration, filtering, and graph walks in :doc:`searching`.
- Check the complete :doc:`/api/index` for all classes and functions.
