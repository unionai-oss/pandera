/**
 * Web Worker that hosts the in-browser Python runtime (Pyodide) for runnable
 * docs pages. Driven by js/pyodide_runner.js.
 *
 * Running Python off the main thread keeps the page responsive while packages
 * install or a cell runs, and lets the page "restart" a stuck runtime by
 * terminating the worker.
 *
 * Protocol (all messages are plain objects):
 *   in:  {type: "init", pyodideVersion, packages, wheel, requirement}
 *        {type: "run", id, code, label}
 *   out: {type: "status", text}
 *        {type: "ready", info}
 *        {type: "fatal", text}
 *        {type: "stream", id, name, text}
 *        {type: "display", id, html, text}   // display(obj) or trailing value
 *        {type: "error", id, text}
 *        {type: "done", id, ok, ms}
 */
// Loaded as a module worker (`new Worker(url, {type: "module"})`): Pyodide
// 314+ is distributed as ES modules, which classic workers can't import.

let pyodide = null;
let runPython = null; // Python coroutine function `_run(cell_id, label, code)`

function post(msg) {
  self.postMessage(msg);
}

// Called from Python (see BOOTSTRAP) to send output for the running cell.
self.pyEmit = function (type, id, a, b) {
  if (type === "stream") post({ type, id, name: a, text: b });
  else if (type === "display") post({ type, id, html: a || null, text: b });
  else if (type === "error") post({ type, id, text: a });
};

const BOOTSTRAP = `
import linecache, sys, types, traceback
import js
from pyodide.code import eval_code_async

_CELL = None


def _emit(kind, a=None, b=None):
    js.pyEmit(kind, _CELL, a, b)


class _Stream:
    def __init__(self, name):
        self.name = name

    def write(self, s):
        if s:
            _emit("stream", self.name, s)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False


sys.stdout = _Stream("stdout")
sys.stderr = _Stream("stderr")


def _rich(obj):
    html = None
    fn = getattr(obj, "_repr_html_", None)
    if callable(fn) and not isinstance(obj, type):
        try:
            html = fn()
        except Exception:
            html = None
    try:
        text = repr(obj)
    except Exception as exc:  # pragma: no cover - defensive
        text = f"<repr failed: {exc!r}>"
    return html, text


def display(*objs):
    """Minimal stand-in for IPython's display()."""
    for obj in objs:
        _emit("display", *_rich(obj))


def _new_namespace():
    # Cells run inside a real module registered in sys.modules so that
    # typing.get_type_hints() (used by DataFrameModel / check_types) can
    # resolve annotations, just like IPython's __main__.
    name = "__docs_session__"
    module = types.ModuleType(name)
    sys.modules[name] = module
    ns = module.__dict__
    ns.update({"__builtins__": __builtins__, "display": display})
    return ns


_NS = _new_namespace()


def _format_exception(exc):
    tb_exc = traceback.TracebackException.from_exception(exc)
    frames = list(tb_exc.stack)
    # Hide Pyodide's own frames: start at the first frame from a docs cell.
    for i, frame in enumerate(frames):
        if frame.filename.startswith("<cell"):
            frames = frames[i:]
            break
    else:
        frames = []
    tb_exc.stack = traceback.StackSummary.from_list(frames)
    return "".join(tb_exc.format())


async def _run(cell_id, label, code):
    global _CELL
    _CELL = cell_id
    filename = f"<cell {label}>"
    # Let tracebacks show the offending source line.
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    try:
        result = await eval_code_async(code, _NS, filename=filename)
    except BaseException as exc:
        _emit("error", _format_exception(exc))
        return False
    finally:
        sys.stdout.flush()
    if result is not None:
        _NS["_"] = result
        display(result)
    return True
`;

async function init(cfg) {
  const base = `https://cdn.jsdelivr.net/pyodide/v${cfg.pyodideVersion}/full/`;
  post({ type: "status", text: "Downloading the Python runtime…" });
  const { loadPyodide } = await import(base + "pyodide.mjs");
  pyodide = await loadPyodide({ indexURL: base });

  const pandera = cfg.wheel || cfg.requirement || "pandera";
  const pkgs = (cfg.packages || []).filter(Boolean);
  post({
    type: "status",
    text: `Installing ${pkgs.concat(["pandera"]).join(", ")}…`,
  });
  await pyodide.loadPackage("micropip");
  const micropip = pyodide.pyimport("micropip");
  // Install the declared packages *before* pandera is imported: optional
  // integrations (e.g. hypothesis for strategies) are detected at import time.
  await micropip.install(pkgs.concat([pandera]));

  post({ type: "status", text: "Importing pandera…" });
  await pyodide.runPythonAsync(BOOTSTRAP);
  runPython = pyodide.globals.get("_run");

  const info = await pyodide.runPythonAsync(`
import sys, importlib.metadata as _md
import pandera
_parts = [f"Python {sys.version.split()[0]}"]
for _dist in ${JSON.stringify(pkgs)}:
    try:
        _parts.append(f"{_dist} {_md.version(_dist)}")
    except Exception:
        pass
_parts.append(f"pandera {pandera.__version__}")
" · ".join(_parts)
`);
  post({ type: "ready", info });
}

// Messages are processed strictly in order: init first, then cells.
let queue = Promise.resolve();

self.onmessage = (event) => {
  const msg = event.data;
  queue = queue.then(async () => {
    if (msg.type === "init") {
      try {
        await init(msg);
      } catch (err) {
        post({ type: "fatal", text: String((err && err.message) || err) });
      }
    } else if (msg.type === "run") {
      const t0 = performance.now();
      let ok = false;
      if (!runPython) {
        post({ type: "error", id: msg.id, text: "Python runtime is not ready." });
      } else {
        try {
          ok = await runPython(msg.id, msg.label, msg.code);
        } catch (err) {
          post({ type: "error", id: msg.id, text: String(err) });
        }
      }
      post({ type: "done", id: msg.id, ok, ms: Math.round(performance.now() - t0) });
    }
  });
};
