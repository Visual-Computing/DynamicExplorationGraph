Building Graphs
===============

This guide covers building, compressing, incrementally updating, saving, and loading Exploration Graphs in Python.

Quick Build
-----------

For most datasets, build a graph directly from a 2D NumPy array with :func:`deglib.build <deglib.builder.build>`:

.. code-block:: python

   import numpy as np
   import deglib

   data = np.random.randn(10_000, 128).astype(np.float32)

   # Build using all CPU cores (FLAS pre-sorting and Auto target enabled by default)
   graph = deglib.build(
       data,
       metric="l2",           # "l2", "cosine", "normalized", "ip", or explicit Metric
       edges_per_vertex=32,
       extend_eps=0.1,
       threads=0,             # 0 = all available CPU cores
       show_progress=True,
   )

Choosing ``metric``
-------------------

High-level metric strings automatically handle normalization and MIPS transforms for ``float32`` / ``float16`` inputs:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``metric``
     - Behavior
   * - ``"l2"`` *(default)*
     - Euclidean distance (works on normalized or unnormalized vectors).
   * - ``"cosine"``
     - Angle similarity on unnormalized vectors. Automatically normalizes database and query vectors.
   * - ``"normalized"``
     - Angle similarity on vectors that are already unit-norm (skips redundant normalization).
   * - ``"ip"`` / ``"mips"``
     - Norm-sensitive Maximum Inner Product Search. Automatically lifts unnormalized vectors during construction and stores ``d``-dim inner-product features.

Compressing Graphs
------------------

You can compress vectors either **during build** (lower build RAM) or **after build** (build in FP32/FP16 first for maximum graph quality, then compress for serving):

.. code-block:: python

   # Option A: Compress directly during build
   graph_8bit = deglib.build(data, metric="cosine", compress="8bit")

   # Option B: Build in FP32 first, then compress
   graph_fp32 = deglib.build(data, metric="cosine")
   graph_compressed = deglib.compress(graph_fp32, "8bit")

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``compress``
     - Target format
   * - ``"32bit"`` / ``"16bit"``
     - Exact ``FP32`` or half-precision ``FP16``.
   * - ``"8bit"`` / ``"auto"``
     - ``Uint7_L2`` on L2, ``Int8_InnerProduct`` on unnormalized IP, or auto-selected ``Uint7_L2`` vs. ``Int8_InnerProduct`` on cosine/normalized data.
   * - ``"4bit"``
     - Packed 4-bit (``Uint4_L2`` or ``Int4_InnerProduct``).
   * - ``"2bit"`` / ``"evp"``
     - Ternary bit-packed ``EVP_InnerProduct``.

Dynamic & Incremental Updates
-----------------------------

To insert and delete vectors over time without rebuilding the index, create a mutable graph and use :class:`~deglib.builder.GraphBuilder`:

.. code-block:: python

   import numpy as np
   import deglib
   from deglib.builder import GraphBuilder, OptimizationTarget

   dim = 128
   graph = deglib.graph.create_dynamic_empty(
       dim=dim,
       edges_per_vertex=32,
       metric=deglib.Metric.FP32_L2,
   )

   builder = GraphBuilder(
       graph,
       optimization_target=OptimizationTarget.StreamingData,
       seed=42,
   )

   # Queue additions and removals
   labels = np.array([101, 102, 103], dtype=np.uint32)
   features = np.random.randn(3, dim).astype(np.float32)
   builder.add_entry(labels, features)
   builder.remove_entry(101)

   # Execute queued updates
   status = builder.build()
   print(f"Step {status.step}: +{status.added}, -{status.deleted}")

Optimization Target
-------------------

All targets support adding and removing vertices; :class:`~deglib.builder.OptimizationTarget` controls how new batches are inserted:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Target
     - Multi-Threaded
     - Best Used For
   * - ``OptimizationTarget.Auto``
     - Automatic
     - Default in :func:`deglib.build <deglib.builder.build>`. Predicts ``LowLID`` vs. ``StreamingData`` from dataset geometry.
   * - ``OptimizationTarget.LowLID``
     - Yes
     - Default in :class:`~deglib.builder.GraphBuilder`. Standard datasets with low Local Intrinsic Dimensionality (LID :math:`\le` 15).
   * - ``OptimizationTarget.HighLID``
     - Yes
     - Datasets with high Local Intrinsic Dimensionality (LID > 15).
   * - ``OptimizationTarget.StreamingData``
     - No
     - Unknown LID or shifting distributions.

Builder Parameters
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Parameter
     - Default
     - Description
   * - ``edges_per_vertex``
     - ``32``
     - Fixed outgoing degree of each vertex. Higher values improve recall at the cost of memory and search speed.
   * - ``extend_k``
     - ``edges_per_vertex * 2``
     - Candidate pool size during vertex insertion. Values :math:`\le` ``edges_per_vertex`` default to ``edges_per_vertex * 2``.
   * - ``extend_eps``
     - ``0.1``
     - Exploration margin during insertion. Higher values produce better graph quality at slower build speed.
   * - ``improve_k``
     - ``edges_per_vertex``
     - Candidate pool size during 2-hop edge repair (deletions and optional improvement passes).
   * - ``improve_eps``
     - ``0.001``
     - Exploration margin during edge improvement searches.
   * - ``max_path_length``
     - ``5``
     - Maximum edge-swap path length per improvement attempt.
   * - ``improve_tries``
     - ``0``
     - Extra random 2-hop improvement passes per build step. Keep ``0`` for batch builds; set ``> 0`` to continuously refine dynamic graphs.

Graph Modes & Persistence
-------------------------

All graphs in ``deglib`` are instances of :class:`~deglib.graph.DynamicExplorationGraph`, backed by one of three storage modes:

.. list-table::
   :header-rows: 1
   :widths: 24 36 40

   * - Mode
     - Creation / Loading
     - Use Case
   * - **Read-Only**
     - :func:`deglib.load_graph <deglib.graph.load_readonly_graph>`, :meth:`~deglib.graph.DynamicExplorationGraph.to_readonly`
     - Immutable, lowest memory footprint, fastest serving.
   * - **Fixed-Capacity Mutable**
     - :func:`~deglib.graph.create_empty`, :func:`~deglib.graph.load_mutable_graph`
     - Pre-allocated capacity when maximum vector count is known (returned by :func:`deglib.build <deglib.builder.build>`).
   * - **Dynamic Mutable**
     - :func:`~deglib.graph.create_dynamic_empty`, :func:`~deglib.graph.load_dynamic_graph`
     - Grows in chunks (e.g. 1024 vertices) for open-ended streaming data.

Any graph mode can be saved with :meth:`~deglib.graph.DynamicExplorationGraph.save_graph` and reloaded into any mode:

.. code-block:: python

   graph.save_graph("my_graph.deg")

   readonly_graph = deglib.load_graph("my_graph.deg")
   dynamic_graph = deglib.graph.load_dynamic_graph("my_graph.deg")
   mutable_graph = deglib.graph.load_mutable_graph("my_graph.deg", capacity=20_000)

Explicit Metrics
----------------

When working with pre-quantized arrays or low-level factories, pass an explicit :class:`~deglib.distances.Metric`:

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Metric Enum
     - NumPy Dtype
     - Description
   * - ``Metric.FP32_L2`` / ``Metric.FP32_InnerProduct``
     - ``np.float32``
     - 32-bit float L2 / Inner Product.
   * - ``Metric.FP16_L2`` / ``Metric.FP16_InnerProduct``
     - ``np.float16`` / ``np.uint16``
     - 16-bit half-precision L2 / Inner Product.
   * - ``Metric.Int8_InnerProduct``
     - ``np.int8``
     - 8-bit signed integer Inner Product.
   * - ``Metric.Uint8_L2`` / ``Uint8_InnerProduct`` / ``Uint8_L1``
     - ``np.uint8``
     - 8-bit unsigned integer L2 / Inner Product / L1.
   * - ``Metric.Uint7_L2`` / ``Metric.Uint7_InnerProduct``
     - ``np.int8``
     - 7-bit unsigned integer codes in ``[0, 127]``, L2 / Inner Product.
   * - ``Metric.Int4_InnerProduct``
     - ``np.uint8``
     - 4-bit signed integer Inner Product (packed 2 per byte).
   * - ``Metric.Uint4_L2`` / ``Uint4_InnerProduct`` / ``Uint4_L1``
     - ``np.uint8``
     - 4-bit unsigned integer L2 / Inner Product / L1 (packed 2 per byte).
   * - ``Metric.EVP_InnerProduct``
     - ``np.uint8``
     - Bit-packed ternary EVP Inner Product.
