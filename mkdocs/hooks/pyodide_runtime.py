"""MkDocs hook: ship a pandera wheel for runnable (Pyodide) docs pages.

Pages that set ``runnable:`` in their front matter get Run/Edit buttons on
their Python code blocks (see ``overrides/main.html`` and
``js/pyodide_runner.js``). The in-browser runtime installs pandera with
``micropip``. To make sure readers run the code the docs were built from (not
whatever release happens to be on PyPI), this hook builds a wheel from the
local checkout and copies it into the site at ``pyodide/<wheel>``.

The wheel is rebuilt only when a file under ``pandera/`` is newer than the
cached wheel, so ``mkdocs serve`` rebuilds stay fast. If no build tool is
available, the runtime falls back to the ``extra.pyodide.requirement`` from
PyPI (default ``pandera``).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("mkdocs.hooks.pyodide_runtime")

_SITE_SUBDIR = "pyodide"


def _repo_root(config) -> Path:
    return Path(config["config_file_path"]).parent


def _newest_source_mtime(root: Path) -> float:
    paths = [root / "pyproject.toml", *root.joinpath("pandera").rglob("*.py")]
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def _build_wheel(root: Path, out_dir: Path) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wheels = sorted(
        out_dir.glob("pandera-*.whl"), key=lambda p: p.stat().st_mtime
    )
    if wheels and wheels[-1].stat().st_mtime >= _newest_source_mtime(root):
        return wheels[-1]

    for old in wheels:
        old.unlink()
    commands = []
    if shutil.which("uv"):
        commands.append(
            ["uv", "build", "--wheel", "--out-dir", str(out_dir), "-q"]
        )
    commands.append(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "-q",
            "-w",
            str(out_dir),
            ".",
        ]
    )
    for cmd in commands:
        try:
            subprocess.run(
                cmd, cwd=root, check=True, capture_output=True, timeout=300
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.debug(
                "pyodide_runtime: `%s` failed: %s", " ".join(cmd[:2]), exc
            )
            continue
        built = sorted(
            out_dir.glob("pandera-*.whl"), key=lambda p: p.stat().st_mtime
        )
        if built:
            return built[-1]
    return None


def on_config(config):
    extra = config.setdefault("extra", {})
    pyodide = extra.setdefault("pyodide", {})
    if not pyodide.get("local_wheel", True):
        return config

    root = _repo_root(config)
    wheel = _build_wheel(root, root / ".cache" / "pyodide-wheel")
    if wheel is None:
        log.warning(
            "pyodide_runtime: could not build a pandera wheel; runnable pages "
            "will install '%s' from PyPI instead.",
            pyodide.get("requirement", "pandera"),
        )
        return config
    pyodide["_wheel_path"] = str(wheel)
    pyodide["wheel"] = f"{_SITE_SUBDIR}/{wheel.name}"
    return config


def on_post_build(config):
    src = config["extra"].get("pyodide", {}).get("_wheel_path")
    if not src:
        return
    dest = Path(config["site_dir"]) / _SITE_SUBDIR
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / Path(src).name)
