"""Built-in methods. Importing this package registers the methods of every module in this folder.

Each module covers one family and registers its methods with
:func:`conf_fiber.bench.register`. New modules need no edit here: every module in
this folder is imported, so adding a family is adding a file. A module whose
optional dependency is missing still imports; its methods are listed as
unavailable and skipped by the runner.
"""

from __future__ import annotations

import importlib
import pkgutil

for _info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
    if not _info.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_info.name}")
