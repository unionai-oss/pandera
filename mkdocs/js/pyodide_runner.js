/**
 * Runnable code cells for docs pages, powered by Pyodide.
 *
 * Loaded only on pages with `runnable` metadata (see overrides/main.html),
 * which the exec-codes plugin sets when a page has cells that can run in
 * Pyodide (pandera/_docs/runnable.py). Each such cell is marked with a
 * `div.doc-exec-runnable` right after its code block and gets Run / Edit
 * controls; other code blocks stay static. (A page with no markers but
 * hand-written `runnable:` front matter makes every Python block runnable.)
 * All cells on a page share one Python session that runs in a Web Worker
 * (js/pyodide_worker.js), started lazily on first Run.
 *
 * Running a cell first runs any earlier cells that have not run yet, so readers
 * can jump straight to an example without a NameError. Output rendered at build
 * time by the exec-codes plugin (pre.doc-exec-*) stays visible until the cell
 * is run live.
 */
(function () {
  "use strict";

  var CODEMIRROR = "https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.18/";

  var cfgEl = document.getElementById("pandera-runtime-config");
  if (!cfgEl) return;
  var cfg = JSON.parse(cfgEl.textContent);
  cfg.worker = new URL(cfg.worker, window.location.href).href;
  if (cfg.wheel) cfg.wheel = new URL(cfg.wheel, window.location.href).href;

  var cells = [];
  var cellsById = {};
  var worker = null;
  var phase = "idle"; // idle | starting | ready | error
  var ready = null; // Promise resolved when the runtime is ready
  var readyCallbacks = null;
  var pending = {}; // run id -> resolve(ok)
  var chain = Promise.resolve(); // serializes cell execution
  var nextRunId = 1;
  var execCount = 0;
  var generation = 0; // bumped on restart; stale callbacks check it
  var panel = null;

  // ---------------------------------------------------------------- helpers

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function button(label, title, onClick) {
    var b = el("button", "pr-btn", label);
    b.type = "button";
    if (title) b.title = title;
    b.addEventListener("click", onClick);
    return b;
  }

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = function () {
        reject(new Error("Failed to load " + src));
      };
      document.head.appendChild(s);
    });
  }

  // Raw HTML injected inside indented containers (tabs, admonitions) is
  // wrapped in a paragraph by Markdown, which the browser splits into empty
  // <p> siblings around it. Skip those when walking between elements.
  function isEmptyP(node) {
    return node && node.tagName === "P" && !node.textContent.trim() && !node.children.length;
  }

  function nextSibling(node) {
    var sib = node.nextElementSibling;
    while (isEmptyP(sib)) sib = sib.nextElementSibling;
    return sib;
  }

  function prevSibling(node) {
    var sib = node.previousElementSibling;
    while (isEmptyP(sib)) sib = sib.previousElementSibling;
    return sib;
  }

  var cmPromise = null;
  function loadCodeMirror() {
    if (!cmPromise) {
      var css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = CODEMIRROR + "codemirror.min.css";
      document.head.appendChild(css);
      cmPromise = loadScript(CODEMIRROR + "codemirror.min.js")
        .then(function () {
          return loadScript(CODEMIRROR + "mode/python/python.min.js");
        })
        .then(function () {
          return window.CodeMirror;
        });
    }
    return cmPromise;
  }

  // ---------------------------------------------------------------- runtime

  function setPanel(state, text) {
    if (!panel) return;
    panel.root.setAttribute("data-state", state);
    panel.text.textContent = text;
    panel.start.hidden = state !== "idle" && state !== "error";
    panel.restart.hidden = state === "idle";
  }

  function onWorkerMessage(event) {
    var msg = event.data;
    var cell = msg.id != null ? cellsById[msg.id] : null;
    switch (msg.type) {
      case "status":
        setPanel("starting", msg.text);
        // The panel may be far up the page: mirror progress on the cells
        // waiting for the runtime.
        cells.forEach(function (c) {
          if (c.waiting) setStatus(c, msg.text, "running");
        });
        break;
      case "ready":
        phase = "ready";
        setPanel("ready", "Python is ready · " + msg.info);
        readyCallbacks.resolve();
        break;
      case "fatal":
        failRuntime(msg.text);
        break;
      case "stream":
        if (cell) appendStream(cell, msg.name, msg.text);
        break;
      case "display":
        if (cell) appendDisplay(cell, msg.html, msg.text);
        break;
      case "error":
        if (cell) cell.out.appendChild(el("pre", "pr-error", msg.text));
        break;
      case "done":
        if (pending[msg.id]) {
          pending[msg.id](msg);
          delete pending[msg.id];
        }
        break;
    }
  }

  function failRuntime(text) {
    phase = "error";
    setPanel("error", "Python failed to start: " + text);
    if (readyCallbacks) readyCallbacks.reject(new Error(text));
    // Allow "Start Python" to retry from scratch.
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    readyCallbacks = null;
  }

  function ensureRuntime() {
    if (ready) return ready;
    phase = "starting";
    setPanel("starting", "Starting Python…");
    ready = new Promise(function (resolve, reject) {
      readyCallbacks = { resolve: resolve, reject: reject };
    });
    try {
      worker = new Worker(cfg.worker, { type: "module" });
    } catch (err) {
      failRuntime(String(err));
      return ready;
    }
    worker.onmessage = onWorkerMessage;
    worker.onerror = function (event) {
      failRuntime(event.message || "worker error");
    };
    worker.postMessage({
      type: "init",
      pyodideVersion: cfg.pyodideVersion,
      packages: cfg.packages,
      wheel: cfg.wheel,
      requirement: cfg.requirement,
    });
    return ready;
  }

  function restartRuntime() {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    readyCallbacks = null;
    phase = "idle";
    execCount = 0;
    generation += 1;
    Object.keys(pending).forEach(function (id) {
      pending[id]({ ok: false, interrupted: true });
    });
    pending = {};
    chain = Promise.resolve();
    cells.forEach(function (cell) {
      cell.ran = false;
      if (cell.busy) setStatus(cell, "Interrupted", "error");
      cell.busy = false;
    });
    setPanel("idle", "Python session restarted. Run any cell to start a new one.");
  }

  // ------------------------------------------------------------------ cells

  function setStatus(cell, text, kind) {
    cell.status.textContent = text;
    cell.status.setAttribute("data-kind", kind || "");
  }

  function appendStream(cell, name, text) {
    var last = cell.out.lastElementChild;
    if (!last || !last.classList.contains("pr-stream-" + name)) {
      last = el("pre", "pr-stream pr-stream-" + name);
      cell.out.appendChild(last);
    }
    last.textContent += text;
  }

  function appendDisplay(cell, html, text) {
    if (html) {
      var div = el("div", "pr-html");
      div.innerHTML = html; // output of the reader's own code, run locally
      cell.out.appendChild(div);
    } else {
      cell.out.appendChild(el("pre", "pr-text", text));
    }
  }

  function getCode(cell) {
    return cell.editor ? cell.editor.getValue() : cell.original;
  }

  function execute(cell, note) {
    var id = nextRunId++;
    cellsById[id] = cell;
    cell.busy = true;
    cell.out.innerHTML = "";
    cell.out.hidden = false;
    if (cell.staticOut) cell.staticOut.hidden = true;
    setStatus(cell, note || "Running…", "running");
    return new Promise(function (resolve) {
      pending[id] = resolve;
      worker.postMessage({ type: "run", id: id, code: getCode(cell), label: cell.label });
    }).then(function (msg) {
      cell.busy = false;
      if (msg.interrupted) return false;
      cell.ran = true;
      execCount += 1;
      var count = "[" + execCount + "]";
      if (msg.ok) setStatus(cell, count + " ✓ " + msg.ms + " ms", "ok");
      else if (cell.raises) setStatus(cell, count + " ✓ raised, as expected", "ok");
      else setStatus(cell, count + " ✗ raised an exception", "error");
      // A cell that raises on purpose doesn't stop "Run all" or the
      // automatic run of earlier cells.
      return msg.ok || cell.raises;
    });
  }

  function enqueue(fn) {
    var result = chain.then(fn);
    chain = result.catch(function () {});
    return result;
  }

  function runCell(cell) {
    setStatus(cell, phase === "ready" ? "Queued…" : "Starting Python…", "running");
    cell.waiting = phase !== "ready";
    var gen = generation;
    return enqueue(function () {
      return ensureRuntime().then(function () {
        cell.waiting = false;
        if (gen !== generation) return false;
        var idx = cells.indexOf(cell);
        var earlier = cells.slice(0, idx).filter(function (c) {
          return !c.ran;
        });
        var step = Promise.resolve(true);
        earlier.forEach(function (prev) {
          step = step.then(function (ok) {
            return ok ? execute(prev, "Running (needed by a later cell)…") : false;
          });
        });
        return step.then(function (ok) {
          if (gen !== generation) return false;
          if (!ok) {
            setStatus(cell, "Not run: an earlier cell raised an exception", "error");
            return false;
          }
          return execute(cell);
        });
      });
    }).catch(function (err) {
      cell.waiting = false;
      if (gen === generation) {
        setStatus(cell, "Python is unavailable: " + err.message, "error");
      }
    });
  }

  function runAll() {
    return enqueue(function () {
      return ensureRuntime().then(function () {
        var step = Promise.resolve(true);
        cells.forEach(function (cell) {
          step = step.then(function (ok) {
            return ok ? execute(cell) : false;
          });
        });
        return step;
      });
    }).catch(function () {});
  }

  function startEditing(cell) {
    if (cell.editor) {
      cell.editor.focus();
      return;
    }
    cell.editBtn.disabled = true;
    loadCodeMirror()
      .then(function (CodeMirror) {
        var editor = CodeMirror(
          function (node) {
            cell.block.replaceWith(node);
          },
          {
            value: cell.original,
            mode: "python",
            indentUnit: 4,
            lineWrapping: false,
            viewportMargin: Infinity,
            extraKeys: {
              "Shift-Enter": function () {
                runCell(cell);
              },
              "Ctrl-Enter": function () {
                runCell(cell);
              },
              "Cmd-Enter": function () {
                runCell(cell);
              },
              Tab: function (cm) {
                if (cm.somethingSelected()) cm.indentSelection("add");
                else cm.replaceSelection("    ");
              },
              "Shift-Tab": function (cm) {
                cm.indentSelection("subtract");
              },
            },
          }
        );
        cell.editor = editor;
        cell.root.classList.add("pr-editing");
        cell.editBtn.hidden = true;
        cell.resetBtn.hidden = false;
        editor.focus();
        editor.setCursor(editor.lineCount(), 0);
      })
      .catch(function (err) {
        cell.editBtn.disabled = false;
        setStatus(cell, "Editor failed to load: " + err.message, "error");
      });
  }

  function resetCell(cell) {
    if (!cell.editor) return;
    cell.editor.getWrapperElement().replaceWith(cell.block);
    cell.editor = null;
    cell.root.classList.remove("pr-editing");
    cell.editBtn.hidden = false;
    cell.editBtn.disabled = false;
    cell.resetBtn.hidden = true;
  }

  function makeCell(block, index) {
    var code = block.querySelector("code");
    if (!code) return null;
    var root = el("div", "pr-cell");
    block.parentNode.insertBefore(root, block);
    root.appendChild(block);

    // Drop the runnable marker; build-time output (exec-codes plugin)
    // directly follows the fence.
    var marker = nextSibling(root);
    var outputNext = false;
    var raises = false;
    if (marker && marker.classList.contains("doc-exec-runnable")) {
      outputNext = marker.getAttribute("data-output") === "next";
      raises = marker.getAttribute("data-raises") === "true";
      marker.remove();
    }
    var staticOut = null;
    var sib = nextSibling(root);
    var isStatic = function (node) {
      if (!node) return false;
      if (node.matches("pre.doc-exec-stdout, pre.doc-exec-result, pre.doc-exec-error")) {
        return true;
      }
      // A hand-written output block right below an illustrative example.
      if (outputNext && node.classList.contains("highlight")) {
        outputNext = false;
        return true;
      }
      return false;
    };
    while (isStatic(sib)) {
      if (!staticOut) staticOut = el("div", "pr-static-output");
      var next = nextSibling(sib);
      staticOut.appendChild(sib);
      sib = next;
    }

    var cell = {
      root: root,
      block: block,
      original: code.textContent.replace(/\n+$/, ""),
      label: String(index + 1),
      editor: null,
      ran: false,
      busy: false,
      raises: raises,
      staticOut: staticOut,
    };

    var bar = el("div", "pr-toolbar");
    var runBtn = button("▶ Run", "Run this cell (Shift+Enter while editing)", function () {
      runCell(cell);
    });
    runBtn.classList.add("pr-btn-primary");
    cell.editBtn = button("✎ Edit", "Edit this code", function () {
      startEditing(cell);
    });
    cell.resetBtn = button("↺ Reset", "Restore the original code", function () {
      resetCell(cell);
    });
    cell.resetBtn.hidden = true;
    cell.status = el("span", "pr-status");
    bar.appendChild(runBtn);
    bar.appendChild(cell.editBtn);
    bar.appendChild(cell.resetBtn);
    bar.appendChild(cell.status);
    root.appendChild(bar);

    if (staticOut) root.appendChild(staticOut);
    cell.out = el("div", "pr-output");
    cell.out.hidden = true;
    root.appendChild(cell.out);
    return cell;
  }

  function makePanel(firstCell) {
    var root = document.querySelector(".pr-runtime") || el("div", "pr-runtime");
    root.innerHTML = "";
    var dot = el("span", "pr-dot");
    var text = el("span", "pr-runtime-text");
    var actions = el("span", "pr-runtime-actions");
    var start = button("Start Python", "Start the in-browser Python runtime", function () {
      ensureRuntime().catch(function () {});
    });
    start.classList.add("pr-btn-primary");
    var all = button("▶ Run all", "Run every cell on this page, in order", runAll);
    var restart = button("Restart", "Stop Python and start a fresh session", restartRuntime);
    actions.appendChild(start);
    actions.appendChild(all);
    actions.appendChild(restart);
    root.appendChild(dot);
    root.appendChild(text);
    root.appendChild(actions);
    if (!root.parentNode) {
      // Insert at the top level of the article, before the block holding
      // the first cell (which may be nested in a tab or admonition).
      var anchor = firstCell.root;
      var article = anchor.closest("article") || anchor.parentNode;
      while (anchor.parentNode && anchor.parentNode !== article) anchor = anchor.parentNode;
      article.insertBefore(root, anchor);
    }
    panel = { root: root, text: text, start: start, restart: restart };
    setPanel(
      "idle",
      "The code on this page runs in your browser with Pyodide. " +
        "Press Run on any cell; the first start takes a few seconds."
    );
  }

  function setup() {
    var blocks = [];
    var markers = document.querySelectorAll(".md-content .doc-exec-runnable");
    if (markers.length) {
      Array.prototype.forEach.call(markers, function (marker) {
        var block = prevSibling(marker);
        if (block && block.classList.contains("highlight")) blocks.push(block);
      });
    } else {
      blocks = Array.prototype.slice.call(
        document.querySelectorAll(
          ".md-content .language-python.highlight, .md-content .language-py.highlight"
        )
      );
    }
    blocks.forEach(function (block) {
      if (block.closest(".pr-norun")) return;
      var cell = makeCell(block, cells.length);
      if (cell) cells.push(cell);
    });
    if (cells.length) makePanel(cells[0]);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setup);
  } else {
    setup();
  }
})();
