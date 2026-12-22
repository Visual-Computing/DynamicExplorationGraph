Quickstart
==========

This quickstart guide demonstrates how to build an Exploration Graph, save and load it, and perform nearest neighbor search in under two minutes.

Core Workflow
-------------

A typical ``deglib`` workflow consists of four simple steps:

1. **Prepare Data**: Feature vectors represented as a 2D float32 NumPy array.
2. **Build Index**: Construct an Exploration Graph using :func:`deglib.build`.
3. **Query the Index**: Find the ``k`` nearest neighbors with :meth:`~deglib.graph.DynamicExplorationGraph.search`.
4. **Save & Reload**: Persist the search graph to disk for production reuse.

Complete Example
----------------

.. code-block:: python

   import numpy as np
   import deglib

   # 1. Generate sample feature vectors (10,000 vectors of 128 dimensions)
   num_samples, dim = 10_000, 128
   data = np.random.randn(num_samples, dim).astype(np.float32)

   # 2. Build the Exploration Graph
   graph = deglib.build(
       data,
       edges_per_vertex=30,  # target number of edges per vertex
       extend_eps=0.1,       # exploration parameter during construction
   )
   print(f"Graph built with {graph.size()} vertices.")

   # 3. Query the index for the 10 nearest neighbors
   query = np.random.randn(dim).astype(np.float32)
   res = graph.search(query, k=10, eps_or_ef=0.1)

   print("Top-10 nearest neighbor IDs:", res.indices)
   print("Corresponding distances:", res.distances)

   # 4. Save and reload the graph (works for all graph types)
   graph.save_graph("my_graph.deg")

   # Load read-only graph for fast serving
   loaded_graph = deglib.load_graph("my_graph.deg")
   searcher = deglib.searcher(loaded_graph)
   loaded_indices = searcher.search(query, k=10, eps_or_ef=0.1).indices

Batch Querying
--------------

You can search multiple query vectors in parallel by passing a 2D NumPy array:

.. code-block:: python

   # Search for 100 queries simultaneously using available CPU threads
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

- Learn about advanced building strategies and incremental loading in :doc:`building_graphs`.
- Explore query filtering and two-stage re-ranking in :doc:`searching`.
- Check the complete :doc:`/api/index` for detailed parameter specifications.

