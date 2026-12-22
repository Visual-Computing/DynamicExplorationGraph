.. _dynamic_exploration_graph:

Graph
=====

The ``DynamicExplorationGraph`` is the central graph class for building, searching, exploring, and saving Exploration Graphs.

DynamicExplorationGraph
-----------------------

.. autoclass:: deglib.graph.DynamicExplorationGraph
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Factory & Loader Functions
--------------------------

.. autofunction:: deglib.graph.create_empty

.. autofunction:: deglib.graph.create_dynamic_empty

.. autofunction:: deglib.graph.create_random_graph

.. autofunction:: deglib.graph.load_readonly_graph

.. autofunction:: deglib.graph.load_dynamic_graph

.. autofunction:: deglib.graph.load_mutable_graph

.. autofunction:: deglib.graph.compress

.. autofunction:: deglib.graph.get_num_useful_threads
