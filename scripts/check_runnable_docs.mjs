#!/usr/bin/env node
/**
 * Verify that docs cells marked runnable actually run in Pyodide.
 *
 * The docs build (exec-codes plugin) decides which code cells readers can run
 * in the browser (see pandera/_docs/runnable.py). This script replays those
 * cells, page by page, in a fresh Pyodide session, the way
 * mkdocs/js/pyodide_worker.js does, and reports any cell that fails.
 *
 * Usage:
 *
 *   # 1. build the docs and write the manifest of runnable cells
 *   PANDERA_DOCS_RUNNABLE_MANIFEST=/tmp/runnable.json mkdocs build -d /tmp/site
 *
 *   # 2. install Pyodide for Node (same version as extra.pyodide in mkdocs.yml)
 *   npm install --prefix .cache/pyodide-node pyodide@314.0.8
 *
 *   # 3. replay the cells against the wheel shipped with the site
 *   node scripts/check_runnable_docs.mjs /tmp/runnable.json \
 *     /tmp/site/pyodide/pandera-*.whl [--pyodide-dir .cache/pyodide-node] \
 *     [--page dataframe_models.md]
 *
 * Exits non-zero if any cell fails. Fix failures by excluding the cell
 * (`runnable: {skip: [n]}` in the page's front matter, where n is the cell
 * number printed below), the page (`runnable: false`), or by teaching
 * pandera/_docs/runnable.py about the missing dependency.
 */
import { readFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  if (i === -1) return fallback;
  const [, value] = args.splice(i, 2);
  return value;
};
const pyodideDir = resolve(opt("--pyodide-dir", ".cache/pyodide-node"));
const onlyPage = opt("--page", null);
const [manifestPath, wheelPath] = args;
if (!manifestPath || !wheelPath) {
  console.error("usage: check_runnable_docs.mjs <manifest.json> <pandera.whl> [--pyodide-dir DIR] [--page PAGE]");
  process.exit(2);
}

const { loadPyodide } = await import(
  pathToFileURL(`${pyodideDir}/node_modules/pyodide/pyodide.mjs`).href
);
const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
const wheel = readFileSync(wheelPath);
const wheelName = basename(wheelPath);

// Mirrors the namespace setup in mkdocs/js/pyodide_worker.js.
const BOOTSTRAP = `
import linecache, sys, traceback, types
from pyodide.code import eval_code_async

def display(*objs):
    for obj in objs:
        print(repr(obj))

_mod = types.ModuleType("__docs_session__")
sys.modules[_mod.__name__] = _mod
_NS = _mod.__dict__
_NS.update({"__builtins__": __builtins__, "display": display})

async def _run(label, code):
    filename = f"<cell {label}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    try:
        await eval_code_async(code, _NS, filename=filename)
    except BaseException:
        return traceback.format_exc()
    return None
`;

const quiet = () => {};
let failures = 0;
let total = 0;
const pages = Object.entries(manifest).filter(([page]) => !onlyPage || page === onlyPage);

for (const [page, info] of pages) {
  const t0 = Date.now();
  const py = await loadPyodide({ stdout: quiet, stderr: quiet });
  await py.loadPackage("micropip", { messageCallback: quiet });
  py.FS.writeFile(`/tmp/${wheelName}`, wheel);
  const micropip = py.pyimport("micropip");
  let setupError = null;
  try {
    await micropip.install([...info.packages, `emfs:/tmp/${wheelName}`]);
    await py.runPythonAsync(BOOTSTRAP);
  } catch (err) {
    setupError = String(err);
  }
  const problems = [];
  if (setupError) {
    problems.push(`  setup failed: ${setupError.split("\n").slice(-3).join(" ")}`);
  } else {
    const run = py.globals.get("_run");
    let output = "";
    py.setStdout({ batched: (s) => (output += s + "\n") });
    py.setStderr({ batched: (s) => (output += s + "\n") });
    for (const cell of info.cells) {
      total += 1;
      output = "";
      const error = await run(String(cell.number), cell.code);
      if (error && !cell.raises) {
        problems.push(`  cell ${cell.number} raised:\n${indent(error.trim())}\n  source:\n${indent(cell.code)}`);
      } else if (!error && cell.raises) {
        problems.push(`  cell ${cell.number} was expected to raise, but didn't`);
      }
    }
  }
  const secs = ((Date.now() - t0) / 1000).toFixed(1);
  if (problems.length) {
    failures += problems.length;
    console.log(`✗ ${page} [${info.packages.join(", ")}] ${secs}s`);
    console.log(problems.join("\n"));
  } else {
    console.log(`✓ ${page} (${info.cells.length} cells) [${info.packages.join(", ")}] ${secs}s`);
  }
}

console.log(`\n${total} cells on ${pages.length} pages, ${failures} failure(s)`);
process.exit(failures ? 1 : 0);

function indent(text) {
  return text.replace(/^/gm, "      ");
}
