"""MkDocs plugin that executes inline Python code cells at build time.

The pandera documentation was migrated from Sphinx + ``myst-nb`` to Material
for MkDocs. On the old site ``myst-nb`` executed every ``{code-cell}`` block
during the build and rendered its output. This plugin restores that behaviour:
for each page it matches the converted python fences (in order) against the
``{code-cell}`` bodies in the original ``docs/source/`` file, executes the
matched cells in a fresh page-scoped namespace, and injects each cell's stdout
plus the rendered representation of its trailing expression back into the page
after the code block. Cells whose source carries the ``raises-exception`` tag
render their traceback instead of failing the build.

The plugin is deliberately dependency-light: cells run with plain ``exec`` in a
page-scoped module (registered in ``sys.modules`` so ``typing.get_type_hints``
resolves, just as it does in an IPython kernel) and a few standard-library
helpers, so no Jupyter kernel is required at build time. This mirrors the common
pandera doc pattern (``import`` + print/pandas frames) while keeping the docs
build fast and reliable.

Output is styled with the ``.doc-exec-*`` classes (see ``mkdocs/css/pandera.css``).
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import traceback
import types
import warnings
from pathlib import Path
from typing import Any

from mkdocs.config import config_options
from mkdocs.plugins import BasePlugin

from pandera._docs.runnable import RunnableTracker, pyodide_available

_FENCE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)\n"
    r"(?P=indent)(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def _is_python_fence(info: str) -> bool:
    i = info.strip().lower()
    return bool(i) and i.split()[0] in {"python", "python3", "py", "py3"}


_DIRECTIVE_LINE_RE = re.compile(r"^\s*:[A-Za-z_][A-Za-z0-9_]*:\s")
_CELL_BLOCK_RE = re.compile(
    r"```\{code-cell\}[^\n]*\n(?P<body>.*?)\n```", re.DOTALL
)


def _source_cells(repo_root: Path, src_path: str) -> list[tuple[str, bool]]:
    """Return [(dedented body, raises_exception?), ...] for the Sphinx source.

    The executable cells are matched against the converted MkDocs page by body
    (see :meth:`ExecCodePlugin.on_page_markdown`), so no marker has to be
    embedded in the fence info string (which Material's highlighter cannot
    parse)."""
    src_md = repo_root / "docs" / "source" / src_path
    if not src_md.exists() or src_md.is_dir():
        return []
    text = src_md.read_text()
    out: list[tuple[str, bool]] = []
    for m in _CELL_BLOCK_RE.finditer(text):
        body_lines: list[str] = []
        raises = False
        for ln in m.group("body").splitlines():
            stripped = ln.strip()
            if stripped.startswith(":tags:"):
                if "raises-exception" in stripped:
                    raises = True
                continue
            if _DIRECTIVE_LINE_RE.match(ln):
                continue
            body_lines.append(ln)
        out.append((textwrap.dedent("\n".join(body_lines)).strip(), raises))
    return out


class ExecCodePlugin(BasePlugin):
    """Execute {code-cell}-derived python fences and embed their output.

    Cells are identified without touching the fence's language info: each page's
    python fences are matched, in order, against the ``{code-cell}`` bodies in
    the original ``docs/source/`` file (single source of truth). A fence whose
    dedented body equals the next unmatched source cell is executed in a fresh
    per-page namespace; its stdout plus the trailing expression are injected as
    plain-text <pre> blocks after the fence."""

    config_scheme = (
        # When True, a cell that raises makes the build fail (like myst-nb).
        # When False, the traceback is printed in place of the output instead.
        ("strict", config_options.Type(bool, default=True)),
        ("timeout", config_options.Type(int, default=120)),
    )

    def __init__(self) -> None:
        self._namespaces: dict[str, dict[str, Any]] = {}
        # src_path -> runnable cells, for scripts/check_runnable_docs.mjs.
        self._manifest: dict[str, dict[str, Any]] = {}

    def on_page_markdown(self, markdown: str, page, config, files) -> str:
        src_path = page.file.src_path
        # Only MkDocs content pages have a corresponding Sphinx source.
        cells = _source_cells(
            Path(config["config_file_path"]).parent, src_path
        )
        fences = list(_FENCE_RE.finditer(markdown))
        if not cells and page.meta.get("execute"):
            # MkDocs-native pages (no Sphinx source) opt in with
            # `execute: true` front matter: every python fence is a cell.
            cells = [
                (textwrap.dedent(m.group("body")).strip(), False)
                for m in fences
                if _is_python_fence(m.group("info"))
            ]

        # Browser execution (Pyodide): `runnable: false` in the front matter
        # opts a page out; `runnable: {skip: [n, ...]}` opts out individual
        # python fences (1-based, in page order). See
        # pandera/_docs/runnable.py.
        meta_runnable = page.meta.get("runnable", True)
        tracker = None
        if meta_runnable is not False:
            opts = meta_runnable if isinstance(meta_runnable, dict) else {}
            tracker = RunnableTracker(skip=set(opts.get("skip", [])))
            tracker.packages.update(opts.get("packages", []))

        has_python = any(_is_python_fence(m.group("info")) for m in fences)
        if not cells and (tracker is None or not has_python):
            return markdown

        namespace = self._namespaces.get(src_path)
        if namespace is None:
            namespace = self._namespaces[src_path] = _fresh_module_namespace(
                src_path
            )

        # Pass 1: execute the {code-cell}s and render their output.
        # fence_info: (fence index, body, is_cell, build ok, raised, output)
        fence_info: list[tuple[int, str, bool, bool, bool, str]] = []
        idx = 0
        for i, m in enumerate(fences):
            if not _is_python_fence(m.group("info")):
                continue
            body = textwrap.dedent(m.group("body")).strip()
            if idx < len(cells) and body == cells[idx][0]:
                _, output_html, ok, raised = self._run_cell(
                    body, namespace, src_path, expects_exception=cells[idx][1]
                )
                idx += 1
                fence_info.append((i, body, True, ok, raised, output_html))
            else:
                fence_info.append((i, body, False, False, False, ""))

        # Pass 2: decide which fences readers can run in the browser.
        raised_at = {i: raised for i, _, _, _, raised, _ in fence_info}
        runnable_at: dict[int, bool] = {}
        manifest_cells: list[dict[str, Any]] = []
        if tracker is not None:
            simulated = None
            if any(not is_cell for _, _, is_cell, *_ in fence_info):
                # Illustrative fences (not executed for the static page) are
                # tried by replaying the page in a subprocess, the way the
                # browser session would run it.
                # Skipped fences don't run in the browser, so they don't run
                # in the replay either.
                simulated = _simulate_page(
                    [
                        (
                            body,
                            n not in tracker.skip and pyodide_available(body),
                        )
                        for n, (_, body, *_) in enumerate(fence_info, 1)
                    ],
                    timeout=self.config["timeout"],
                )
            for n, (i, body, is_cell, ok, raised, _) in enumerate(fence_info):
                if is_cell:
                    # The replay must end the way the build did: raising
                    # only if the cell raised (on purpose) at build time.
                    expected = "raised" if raised else "ok"
                    status = simulated[n] if simulated else expected
                    runnable = tracker.add(body, ok and status == expected)
                else:
                    status = simulated[n] if simulated else _SKIPPED
                    if status == "raised" and _shows_error(
                        markdown, fences, i
                    ):
                        # An example that raises on purpose: the output
                        # block right below it shows the error.
                        raised = raised_at[i] = True
                    runnable = tracker.add_optional(
                        body, lambda: status == "ok" or raised
                    )
                runnable_at[i] = runnable
                if runnable:
                    manifest_cells.append(
                        {
                            "number": tracker.count,
                            "code": body,
                            "raises": raised,
                        }
                    )

        # Pass 3: write outputs and runnable markers after each fence.
        outputs = {i: out for i, _, _, _, _, out in fence_info}
        result = []
        last = 0
        for i, m in enumerate(fences):
            result.append(markdown[last : m.end()])
            last = m.end()
            output_html = outputs.get(i, "")
            if runnable_at.get(i):
                marker = '<div class="doc-exec-runnable" hidden'
                if raised_at.get(i):
                    # Raises on purpose (the static output is a traceback).
                    marker += ' data-raises="true"'
                if not output_html and _is_output_fence(
                    markdown, m, fences, i
                ):
                    # The hand-written output block right below is this
                    # cell's static output.
                    marker += ' data-output="next"'
                output_html = marker + "></div>\n" + output_html
            if output_html:
                # Keep the original fence byte-for-byte; append output after.
                indent = m.group("indent")
                # The blank line keeps the HTML out of any paragraph.
                result.append(
                    "\n\n" + textwrap.indent(output_html, indent) + "\n"
                )
        result.append(markdown[last:])

        if tracker is not None and tracker.runnable_count:
            page.meta["runnable"] = {"packages": sorted(tracker.packages)}
            self._manifest[src_path] = {
                "url": page.url,
                "packages": sorted(tracker.packages),
                "cells": manifest_cells,
            }
        else:
            self._manifest.pop(src_path, None)
        return "".join(result)

    def on_post_build(self, config) -> None:
        # Opt-in manifest of runnable cells, used by
        # scripts/check_runnable_docs.mjs to verify them in Pyodide.
        target = os.environ.get("PANDERA_DOCS_RUNNABLE_MANIFEST")
        if target:
            Path(target).write_text(json.dumps(self._manifest, indent=2))

    def _run_cell(
        self, code, namespace, src_path, expects_exception: bool = False
    ):
        stream = io.StringIO()
        last_value: Any = None
        error: str | None = None
        try:
            with contextlib.redirect_stdout(stream):
                last_value = _execute(code, namespace)
        except BaseException:  # noqa: BLE001 - capture for rendering/failure
            error = traceback.format_exc()

        if error:
            if self.config["strict"] and not expects_exception:
                # Raising any exception aborts the build with this message.
                raise RuntimeError(
                    f"exec-codes: cell in `{src_path}` raised:\n{error}\n"
                    f"Source:\n{code}"
                )
            rendered = html.escape(error)
            output = (
                '<pre class="doc-exec-error">'
                f"<b>Exception</b>\n{rendered}</pre>"
            )
            return code, output, expects_exception, True

        parts: list[str] = []
        stdout = stream.getvalue().rstrip("\n")
        if stdout:
            parts.append(
                f'<pre class="doc-exec-stdout">{html.escape(stdout)}</pre>'
            )
        if last_value is not None:
            parts.append(_render_text(last_value))

        if not parts:
            return code, "", True, False
        return code, "\n".join(parts), True, False


_OUTPUT_INFO = {"", "text", "console", "output", "none"}


def _is_output_fence(markdown: str, m, fences, i: int) -> bool:
    """Is the fence after ``fences[i]`` a plain output block right below it?"""
    if i + 1 >= len(fences):
        return False
    nxt = fences[i + 1]
    info = nxt.group("info").strip().lower()
    return (
        info in _OUTPUT_INFO
        and nxt.group("indent") == m.group("indent")
        and not markdown[m.end() : nxt.start()].strip()
    )


_SKIPPED = "skipped"
_ERROR_OUTPUT_RE = re.compile(r"Traceback|\b[A-Z]\w*(Error|Exception)\b")


def _shows_error(markdown: str, fences, i: int) -> bool:
    """Is the fence after ``fences[i]`` an output block showing an error?"""
    return _is_output_fence(markdown, fences[i], fences, i) and bool(
        _ERROR_OUTPUT_RE.search(fences[i + 1].group("body"))
    )


def _simulate_page(fences: list[tuple[str, bool]], timeout: int) -> list[str]:
    """Replay a page's python fences in a subprocess; report how each ended.

    ``fences`` is ``[(code, available), ...]`` in page order; unavailable
    fences (imports Pyodide can't provide) are skipped, as they are in the
    browser. All others run in order in one namespace -- like the reader's
    browser session -- in a temporary directory, in a separate process so
    their side effects (global config, backend registration, files) can't
    leak into the static build.

    Returns one status per fence: ``"ok"``, ``"raised"`` or ``"skipped"``.
    """
    failed = [_SKIPPED] * len(fences)
    with tempfile.TemporaryDirectory(prefix="pandera-docs-") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pandera._docs.mkdocs_exec"],
                input=json.dumps(fences),
                capture_output=True,
                text=True,
                cwd=tmp,
                timeout=timeout,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return failed


def _simulate_main() -> None:
    """Subprocess entry point for :func:`_simulate_page`."""
    fences = json.loads(sys.stdin.read())
    ns = _fresh_module_namespace("simulated-page")
    results = []
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        for code, available in fences:
            if not available:
                results.append(_SKIPPED)
                continue
            try:
                _execute(code, ns)
            except (Exception, SystemExit):
                results.append("raised")
            else:
                results.append("ok")
    print(json.dumps(results))


def _fresh_module_namespace(src_path: str) -> dict[str, Any]:
    """Build an isolated, per-page cell namespace backed by a real module.

    Cells must run inside a module registered in ``sys.modules`` so that
    ``typing.get_type_hints(...)`` (used heavily by pandera's class-based
    DataFrameModel API) can resolve annotations against the module globals —
    the same reason IPython's user namespace is the ``__main__`` module. Each
    page gets its own uniquely-named module so state never leaks across pages.
    """
    digest = hashlib.sha1(src_path.encode()).hexdigest()[:10]
    name = f"_pandera_docs_cells_{digest}"
    module = types.ModuleType(name)
    ns: dict[str, Any] = module.__dict__
    sys.modules[name] = module
    ns.update(
        {
            "__name__": name,
            "__package__": None,
            "__doc__": None,
            "__builtins__": __import__("builtins"),
            "display": display,
        }
    )
    return ns


def display(*objs: Any) -> None:
    """Tiny stand-in for IPython's ``display``: print a text rendering."""
    for obj in objs:
        text = None
        if hasattr(obj, "to_string") and not isinstance(obj, type):
            try:
                text = obj.to_string()
            except Exception:
                text = None
        print(repr(obj) if text is None else text)


def _execute(code: str, namespace: dict[str, Any]) -> Any:
    """Execute *code* in *namespace*; return the value of the last expression."""
    tree = ast.parse(code, mode="exec")
    last = tree.body[-1] if tree.body else None
    if isinstance(last, ast.Expr):
        # Run everything except the final standalone expression, then evaluate
        # that expression and return its value (like an IPython cell's implicit
        # trailing output).
        if len(tree.body) > 1:
            head = ast.Module(body=tree.body[:-1], type_ignores=[])
            exec(compile(head, "<cell>", "exec"), namespace)  # noqa: S102
        expr = ast.Expression(body=last.value)
        return eval(compile(expr, "<cell>", "eval"), namespace)  # noqa: S307
    exec(compile(tree, "<cell>", "exec"), namespace)  # noqa: S102
    return None


def _render_text(value: Any) -> str:
    """Render a cell's trailing value as plain (escaped) text in a <pre>.

    Rendering is deliberately plain-text rather than raw HTML so the injected
    output can never change the surrounding Markdown structure (a DataFrame's
    ``_repr_html_`` goes into a block-level <table>, which broke adjacent
    headings)."""
    if hasattr(value, "to_string"):  # pandas DataFrame / Series
        try:
            text = value.to_string()
            return f'<pre class="doc-exec-result">{html.escape(text)}</pre>'
        except Exception:
            pass
    return f'<pre class="doc-exec-result">{html.escape(repr(value))}</pre>'


if __name__ == "__main__":
    _simulate_main()
