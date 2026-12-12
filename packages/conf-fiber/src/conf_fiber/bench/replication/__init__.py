"""Replications of published tables, run through the benchmark registry.

Each module reproduces one paper's reported numbers. It draws data exactly as
:func:`conf_fiber.bench.run` draws them for the same seed and calls the registered
methods, so a replication runs the same code the benchmark runs.

* :mod:`conf_fiber.bench.replication.mtr_2610_42058`: Tables 1 and 2 of Ramdas and
  Martinez-Taboada (2026), arXiv:2610.42058.
"""
