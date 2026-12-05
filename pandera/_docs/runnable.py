"""Decide which docs code cells can run in the browser (Pyodide).

The ``exec-codes`` plugin (:mod:`pandera._docs.mkdocs_exec`) executes every
docs code cell at build time. This module decides which of those cells can
*also* run in the reader's browser, and which packages a page needs installed
there. A cell is runnable when:

1. it ran at build time without an unexpected exception (illustrative
   fences that the static page doesn't execute are tried by replaying the
   page in a subprocess, see ``_simulate_page`` in
   :mod:`pandera._docs.mkdocs_exec`),
2. every module it imports is available in Pyodide (see ``_MODULES``), and
3. it doesn't use a name defined by an earlier cell that isn't runnable
   (e.g. a ``spark`` session created by a PySpark cell).

Cells that aren't runnable keep their pre-rendered build-time output only.
Unknown third-party modules count as unavailable, so a new integration stays
static until it is added to ``_MODULES`` (and verified with
``scripts/check_runnable_docs.mjs``).
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

# ibis' default backend is DuckDB; its expression repr needs rich.
_IBIS = ("ibis-framework", "duckdb", "pyarrow", "pyarrow-hotfix", "rich")

# Top-level import name -> packages to install with micropip in Pyodide.
# ``None`` marks modules that can't run in Pyodide.
_MODULES: dict[str, tuple[str, ...] | None] = {
    "pandas": ("pandas",),
    "numpy": ("numpy",),
    "polars": ("polars",),
    "pyarrow": ("pyarrow",),
    "ibis": _IBIS,
    "duckdb": ("duckdb",),
    "xarray": ("xarray",),
    "geopandas": ("geopandas",),
    "shapely": ("shapely",),
    "scipy": ("scipy",),
    "hypothesis": ("hypothesis",),
    "pydantic": (),
    "typing_extensions": (),
    "narwhals": ("narwhals",),
    "yaml": ("pyyaml",),
    # No Pyodide build (JVM, native extensions or heavy runtimes).
    "pyspark": None,
    "torch": None,
    "tensordict": None,
    "dask": None,
    "modin": None,
    "ray": None,
    "datafusion": None,
    "fugue": None,
    "frictionless": None,
}

# Components of ``pandera.*`` module names (split on "." and "_") that pull
# in an optional dependency, e.g. ``pandera.typing.polars`` or
# ``pandera.strategies.pandas_strategies``.
_PANDERA_PARTS: dict[str, tuple[str, ...] | None] = {
    "pandas": ("pandas",),
    "polars": ("polars",),
    "ibis": _IBIS,
    "xarray": ("xarray",),
    "geopandas": ("geopandas",),
    "pyarrow": ("pyarrow", "narwhals", "pandas"),
    "narwhals": ("narwhals",),
    "strategies": ("hypothesis",),
    "io": ("pyyaml",),
    # Parsers call `run_sync`, which needs threads whenever an event loop is
    # already running -- as it always is in Pyodide.
    "decisions": None,
    "pyspark": None,
    "tensordict": None,
    "torch": None,
    "dask": None,
    "modin": None,
    "datafusion": None,
    "fastapi": None,
    "frictionless": None,
}

# Standard library modules that don't work in the browser.
_UNSUPPORTED_STDLIB = {
    "subprocess",
    "multiprocessing",
    "tkinter",
    "curses",
    "venv",
    "ensurepip",
}

# Code patterns that need an optional dependency without importing it
# (``None``: the dependency isn't available in Pyodide).
_USAGE: list[tuple[re.Pattern[str], tuple[str, ...] | None]] = [
    (re.compile(r"\.(example|strategy)\("), ("hypothesis",)),
    (re.compile(r"\bHypothesis\b"), ("scipy",)),
    (re.compile(r"\b(to|from)_yaml\("), ("pyyaml",)),
    (re.compile(r"\b(to|read)_(parquet|feather)\("), ("pyarrow",)),
    (re.compile(r"\.to_script\("), ("black",)),
    (re.compile(r"use_narwhals_backend"), ("narwhals",)),
    (re.compile(r"frictionless"), None),
    # xarray's .chunk() creates dask arrays.
    (re.compile(r"\.chunk\("), None),
]


def _module_packages(module: str) -> tuple[str, ...] | None:
    """Packages needed to import *module*, or None if it can't run."""
    top = module.split(".")[0]
    if top == "pandera":
        pkgs: list[str] = []
        parts = [p for seg in module.split(".")[1:] for p in seg.split("_")]
        for part in parts:
            if part in _PANDERA_PARTS:
                needed = _PANDERA_PARTS[part]
                if needed is None:
                    return None
                pkgs.extend(needed)
        # The top-level ``pandera`` namespace falls back to the pandas API.
        return tuple(pkgs) if pkgs else ("pandas",)
    if top in sys.stdlib_module_names:
        return None if top in _UNSUPPORTED_STDLIB else ()
    return _MODULES.get(top)


def _imports(tree: ast.AST) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module:
                modules.append(node.module)
    return modules


def _names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Return (names read, names bound) anywhere in *tree*."""
    loads: set[str] = set()
    stores: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (loads if isinstance(node.ctx, ast.Load) else stores).add(node.id)
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            stores.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                stores.add((alias.asname or alias.name).split(".")[0])
    return loads, stores


_SIMPLE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)


def _free_and_bound(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names a cell reads before binding them, and names it binds."""
    free: set[str] = set()
    bound: set[str] = set()
    for stmt in tree.body:
        loads, stores = _names(stmt)
        if not isinstance(stmt, _SIMPLE):
            # defs, loops, with-blocks, ...: names bound inside the
            # statement (parameters, loop targets) aren't free.
            loads -= stores
        free |= loads - bound
        bound |= stores
    return free, bound


def pyodide_available(code: str) -> bool:
    """Can *code*'s imports (and implicit dependencies) load in Pyodide?"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if any(_module_packages(m) is None for m in _imports(tree)):
        return False
    return not any(
        pkgs is None and pattern.search(code) for pattern, pkgs in _USAGE
    )


@dataclass
class RunnableTracker:
    """Track runnability of a page's cells, in execution order."""

    skip: set[int] = field(default_factory=set)  # 1-based cell numbers
    packages: set[str] = field(default_factory=set)
    count: int = 0  # cells seen
    runnable_count: int = 0
    _tainted: set[str] = field(default_factory=set)

    def _analyze(self, code: str) -> tuple[list[str] | None, set[str]]:
        """Return (packages needed or None if unavailable, names bound)."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None, set()
        free, stores = _free_and_bound(tree)
        if free & self._tainted:
            return None, stores
        needed: list[str] = []
        for module in _imports(tree):
            pkgs = _module_packages(module)
            if pkgs is None:
                return None, stores
            needed.extend(pkgs)
        for pattern, usage_pkgs in _USAGE:
            if pattern.search(code):
                if usage_pkgs is None:
                    return None, stores
                needed.extend(usage_pkgs)
        return needed, stores

    def add(self, code: str, ok: bool) -> bool:
        """Record an executed cell; return True if it can run in Pyodide.

        A cell that can't run taints the names it binds, so later cells that
        depend on them can't run either.
        """
        self.count += 1
        needed, stores = self._analyze(code)
        if needed is None or not ok or self.count in self.skip:
            self._tainted |= stores
            return False
        self._tainted -= stores
        self.packages.update(needed)
        self.runnable_count += 1
        return True

    def add_optional(self, code: str, run: Callable[[], bool]) -> bool:
        """Record an illustrative fence; ``run()`` tries it (if available).

        Illustrative fences are often deliberately incomplete snippets, so a
        failing one is simply left static: it doesn't taint later cells.
        """
        self.count += 1
        needed, _ = self._analyze(code)
        if needed is None or self.count in self.skip or not run():
            return False
        self.packages.update(needed)
        self.runnable_count += 1
        return True
