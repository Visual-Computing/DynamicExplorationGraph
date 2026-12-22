Tuning
======

Dataset profiling and automatic prediction of optimal build targets and quantization formats.

Data Structures
---------------

.. autoclass:: deglib.tuning.DatasetProfile
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

.. autoclass:: deglib.tuning.TargetPrediction
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

.. autoclass:: deglib.tuning.QuantizationPrediction
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Profiling & Prediction Functions
--------------------------------

.. autofunction:: deglib.tuning.measure_dataset_profile

.. autofunction:: deglib.tuning.predict_optimization_target

.. autofunction:: deglib.tuning.predict_quantization

.. autofunction:: deglib.tuning.predict_quantization_normalized
