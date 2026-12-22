Installation
============

Requirements
------------

- **Python**: 3.10 or newer
- **Operating Systems**: Linux (x86_64), Windows (x86_64), macOS (Apple Silicon / ARM64)
- **Runtime Dependencies**: ``numpy>=2.2``, ``psutil``

Install from PyPI
-----------------

Using ``pip``:

.. code-block:: bash

   pip install deglib

Using ``uv``:

.. code-block:: bash

   uv add deglib

Verify Installation
-------------------

Check the installed version and the SIMD instruction set selected for your CPU:

.. code-block:: python

   import deglib

   print("deglib version:", deglib.__version__)
   print("Active SIMD ISA:", deglib.Metric.FP32_L2.get_instruction().name)

Building from Source
--------------------

To install from a local clone (requires a C++20 compiler, CMake, and `uv <https://docs.astral.sh/uv/>`_):

.. code-block:: bash

   git clone https://github.com/Visual-Computing/DynamicExplorationGraph.git
   cd DynamicExplorationGraph/python/
   uv venv
   uv pip install setuptools==83.0.0 nanobind==3.1.0 build==1.5.0 wheel==0.48.0
   uv run python setup.py copy_build_files
   uv pip install -e . --no-build-isolation

*(The same steps work with plain ``python -m venv`` and ``pip`` instead of ``uv``.)*
