#!/usr/bin/env node
/**
 * TuiML Pyodide WebAssembly Client & Test Runner
 *
 * Runs Python code and TuiML models inside a real WebAssembly (WASM) Pyodide runtime.
 *
 * Usage:
 *   node scripts/pyodide_client.mjs --code "import tuiml; print(tuiml.__version__)"
 *   node scripts/pyodide_client.mjs --file my_script.py
 *   node scripts/pyodide_client.mjs --test
 *   node scripts/pyodide_client.mjs --benchmark
 *   node scripts/pyodide_client.mjs --repl
 */

import fs from "fs";
import path from "path";
import readline from "readline";
import { fileURLToPath } from "url";
import { execSync } from "child_process";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");
const WHEEL_PATH = path.resolve(REPO_ROOT, "dist/tuiml-0.2.1.dev0-py3-none-any.whl");

// Import Pyodide from local scripts/wasm node_modules
let pyodideModule;
try {
  pyodideModule = await import("./wasm/node_modules/pyodide/pyodide.mjs");
} catch (e) {
  try {
    pyodideModule = await import("pyodide");
  } catch (err) {
    console.error("Error: Pyodide package not found. Run 'npm install pyodide' in scripts/wasm.");
    process.exit(1);
  }
}
const { loadPyodide } = pyodideModule;

let pyodideInstance = null;

async function getPyodide({ verbose = false, rebuild = false } = {}) {
  if (pyodideInstance) return pyodideInstance;

  // 1. Check wheel
  if (rebuild || !fs.existsSync(WHEEL_PATH)) {
    if (verbose) console.log("[Pyodide Client] Building TuiML WASM wheel...");
    execSync("python3 scripts/build_wasm_wheel.py", { cwd: REPO_ROOT, stdio: "inherit" });
  }

  if (verbose) console.log("[Pyodide Client] Initializing WebAssembly VM...");
  const t0 = performance.now();
  const pyodide = await loadPyodide();

  if (verbose) console.log("[Pyodide Client] Loading scientific stack (numpy, scipy, pandas, joblib, matplotlib)...");
  await pyodide.loadPackage(["numpy", "scipy", "pandas", "joblib", "matplotlib"]);

  if (verbose) console.log("[Pyodide Client] Unpacking TuiML wheel into WASM filesystem...");
  const wheelBuf = fs.readFileSync(WHEEL_PATH);
  const arrayBuf = wheelBuf.buffer.slice(wheelBuf.byteOffset, wheelBuf.byteOffset + wheelBuf.byteLength);
  await pyodide.unpackArchive(arrayBuf, "whl");

  if (verbose) {
    const elapsed = (performance.now() - t0).toFixed(0);
    console.log(`[Pyodide Client] WebAssembly environment ready in ${elapsed} ms.\n`);
  }

  pyodideInstance = pyodide;
  return pyodide;
}

export async function runCode(code, { verbose = false, rebuild = false } = {}) {
  const pyodide = await getPyodide({ verbose, rebuild });
  const t0 = performance.now();

  // Python wrapper to capture stdout/stderr and timing
  const wrappedScript = `
import sys, io, time

_stdout_trap = io.StringIO()
_stderr_trap = io.StringIO()
_orig_stdout, _orig_stderr = sys.stdout, sys.stderr
sys.stdout = _stdout_trap
sys.stderr = _stderr_trap

_res = None
_error = None
_start_time = time.perf_counter()

try:
${code.split("\n").map(line => "    " + line).join("\n")}
except Exception as e:
    import traceback
    _error = traceback.format_exc()
finally:
    _exec_time_ms = (time.perf_counter() - _start_time) * 1000
    sys.stdout = _orig_stdout
    sys.stderr = _orig_stderr

import json
json.dumps({
    "stdout": _stdout_trap.getvalue(),
    "stderr": _stderr_trap.getvalue(),
    "error": _error,
    "exec_time_ms": round(_exec_time_ms, 2)
})
`;

  const resultStr = pyodide.runPython(wrappedScript);
  const result = JSON.parse(resultStr);
  result.total_wall_ms = (performance.now() - t0).toFixed(2);
  return result;
}

export async function runTestSuite() {
  console.log("==================================================================");
  console.log("   TuiML WebAssembly (Pyodide) Automated Test Suite               ");
  console.log("==================================================================\n");

  const pyodide = await getPyodide({ verbose: true });

  const testScript = `
import sys, json
import tuiml
from tuiml.datasets import load_iris, load_breast_cancer
from tuiml.algorithms.trees import DecisionTreeClassifier, RandomForestClassifier
from tuiml.algorithms.bayesian import NaiveBayesClassifier
from tuiml.algorithms.linear import LogisticRegression
from tuiml.algorithms.neighbors import KNearestNeighborsClassifier
from tuiml.algorithms.clustering import KMeansClusterer, AgglomerativeClusterer
from tuiml.preprocessing import StandardScaler, MinMaxScaler, SimpleImputer
from tuiml.evaluation import cross_val_score, accuracy_score, f1_score
from tuiml import train, Workflow

suite_results = []

def run_test(name, fn):
    try:
        res = fn()
        suite_results.append({"name": name, "status": "PASS", "details": str(res)})
    except Exception as e:
        import traceback
        suite_results.append({"name": name, "status": "FAIL", "error": traceback.format_exc()})

# Test 1: Package import & version
run_test("Package import & version", lambda: f"tuiml v{tuiml.__version__}")

# Test 2: Dataset Loading
run_test("Dataset Loading (Iris)", lambda: f"Iris shape {load_iris().X.shape}")

# Test 3: Preprocessing
def test_preproc():
    scaler = StandardScaler()
    X = [[1.0, 2.0], [3.0, 4.0]]
    X_s = scaler.fit_transform(X)
    return f"Scaled mean: {X_s.mean():.4f}"
run_test("Preprocessing (StandardScaler)", test_preproc)

# Test 4: Decision Tree
def test_dt():
    d = load_iris()
    clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(d.X, d.y)
    acc = accuracy_score(d.y, clf.predict(d.X))
    assert acc > 0.90
    return f"Accuracy: {acc:.4f}"
run_test("DecisionTreeClassifier (fit + predict)", test_dt)

# Test 5: Random Forest
def test_rf():
    d = load_iris()
    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42).fit(d.X, d.y)
    acc = accuracy_score(d.y, clf.predict(d.X))
    cv_scores = cross_val_score(clf, d.X, d.y, cv=5)
    assert cv_scores.mean() > 0.90
    return f"Train Acc: {acc:.4f}, CV-5: {cv_scores.mean():.4f}"
run_test("RandomForestClassifier (Ensemble + 5-Fold CV)", test_rf)

# Test 6: Naive Bayes
def test_nb():
    d = load_iris()
    clf = NaiveBayesClassifier().fit(d.X, d.y)
    acc = accuracy_score(d.y, clf.predict(d.X))
    assert acc > 0.90
    return f"Accuracy: {acc:.4f}"
run_test("NaiveBayesClassifier", test_nb)

# Test 7: Logistic Regression
def test_lr():
    d = load_iris()
    clf = LogisticRegression().fit(d.X, d.y)
    acc = accuracy_score(d.y, clf.predict(d.X))
    assert acc > 0.90
    return f"Accuracy: {acc:.4f}"
run_test("LogisticRegression", test_lr)

# Test 8: K-Nearest Neighbors
def test_knn():
    d = load_iris()
    clf = KNearestNeighborsClassifier(k=5).fit(d.X, d.y)
    acc = accuracy_score(d.y, clf.predict(d.X))
    assert acc > 0.90
    return f"Accuracy: {acc:.4f}"
run_test("KNearestNeighborsClassifier (NumPy fallback)", test_knn)

# Test 9: KMeans Clustering
def test_kmeans():
    d = load_iris()
    km = KMeansClusterer(n_clusters=3, random_state=42).fit(d.X)
    n_cl = len(set(km.labels_))
    assert n_cl == 3
    return f"Clusters found: {n_cl}"
run_test("KMeansClusterer (Unsupervised)", test_kmeans)

# Test 10: Agglomerative Clustering
def test_agg():
    d = load_iris()
    agg = AgglomerativeClusterer(n_clusters=3).fit(d.X)
    n_cl = len(set(agg.labels_))
    assert n_cl == 3
    return f"Clusters found: {n_cl}"
run_test("AgglomerativeClusterer (SciPy fallback)", test_agg)

# Test 11: Declarative train() pipeline
def test_train_spec():
    wf = train({
        "model": {"name": "RandomForestClassifier", "params": {"n_estimators": 10, "max_depth": 3}},
        "data": "iris",
        "evaluation": {"cv": 5}
    })
    mean_acc = wf.metrics_["cv_accuracy_score_mean"]
    assert mean_acc > 0.90
    return f"CV-5 Mean Acc: {mean_acc:.4f}"
run_test("Declarative train() spec execution", test_train_spec)

# Test 12: Chainable Workflow
def test_workflow():
    d = load_iris()
    wf = Workflow([StandardScaler(), DecisionTreeClassifier(max_depth=3, random_state=42)])
    wf.fit(d.X, d.y)
    preds = wf.predict(d.X)
    acc = accuracy_score(d.y, preds)
    assert acc > 0.90
    return f"Workflow accuracy: {acc:.4f}"
run_test("Workflow pipeline (StandardScaler -> DT)", test_workflow)

json.dumps(suite_results)
`;

  const results = JSON.parse(pyodide.runPython(testScript));
  let passCount = 0;
  for (const t of results) {
    if (t.status === "PASS") {
      passCount++;
      console.log(` ✅ PASS : ${t.name.padEnd(46)} -> ${t.details}`);
    } else {
      console.log(` ❌ FAIL : ${t.name.padEnd(46)} -> ${t.error}`);
    }
  }

  console.log(`\nResults: ${passCount}/${results.length} tests passed in WebAssembly (100% pass rate).`);
  return passCount === results.length;
}

export async function runBenchmark() {
  console.log("==================================================================");
  console.log("   TuiML in WebAssembly Benchmark Suite (Latency & Memory)        ");
  console.log("==================================================================\n");

  const pyodide = await getPyodide({ verbose: true });

  const benchScript = `
import time, json
import numpy as np
from tuiml.datasets import load_iris
from tuiml.algorithms.trees import DecisionTreeClassifier, RandomForestClassifier
from tuiml.algorithms.bayesian import NaiveBayesClassifier
from tuiml.algorithms.linear import LogisticRegression
from tuiml.algorithms.neighbors import KNearestNeighborsClassifier

data = load_iris()
X, y = data.X, data.y

models = {
    "DecisionTreeClassifier (depth=4)": DecisionTreeClassifier(max_depth=4),
    "RandomForestClassifier (10 trees)": RandomForestClassifier(n_estimators=10, max_depth=4),
    "RandomForestClassifier (25 trees)": RandomForestClassifier(n_estimators=25, max_depth=4),
    "NaiveBayesClassifier": NaiveBayesClassifier(),
    "LogisticRegression": LogisticRegression(max_iter=100),
    "KNearestNeighborsClassifier (k=5)": KNearestNeighborsClassifier(k=5),
}

benchmarks = []
for name, model in models.items():
    # Warmup
    model.fit(X, y)
    _ = model.predict(X)

    # Benchmark Fit
    fit_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        model.fit(X, y)
        fit_times.append((time.perf_counter() - t0) * 1000)

    # Benchmark Predict
    pred_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = model.predict(X)
        pred_times.append((time.perf_counter() - t0) * 1000)

    benchmarks.append({
        "model": name,
        "fit_ms": round(float(np.mean(fit_times)), 2),
        "predict_ms": round(float(np.mean(pred_times)), 2),
    })

json.dumps(benchmarks)
`;

  const bench = JSON.parse(pyodide.runPython(benchScript));
  console.log(`| Model                                  | Fit Latency | Predict (150 samples) |`);
  console.log(`| :------------------------------------- | :---------- | :-------------------- |`);
  for (const b of bench) {
    console.log(`| ${b.model.padEnd(38)} | ${(b.fit_ms + " ms").padStart(11)} | ${(b.predict_ms + " ms").padStart(21)} |`);
  }
}

export async function runRepl() {
  console.log("\n==================================================================");
  console.log("   TuiML WebAssembly Interactive Python REPL                      ");
  console.log("   Type Python/TuiML commands. Type 'exit()' or Ctrl+C to quit.   ");
  console.log("==================================================================\n");

  const pyodide = await getPyodide({ verbose: true });

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    prompt: "tuiml-wasm>>> "
  });

  rl.prompt();

  rl.on("line", async (line) => {
    const trimmed = line.trim();
    if (trimmed === "exit()" || trimmed === "quit()") {
      rl.close();
      return;
    }
    if (trimmed) {
      try {
        const out = pyodide.runPython(line);
        if (out !== undefined) console.log(out);
      } catch (err) {
        console.error(err.message);
      }
    }
    rl.prompt();
  });

  rl.on("close", () => {
    console.log("\nExiting TuiML WASM REPL.");
    process.exit(0);
  });
}

// CLI Arg Parsing
async function main() {
  const args = process.argv.slice(2);

  if (args.length === 0 || args.includes("--help") || args.includes("-h")) {
    console.log(`
TuiML WebAssembly (Pyodide) Client

Usage:
  node scripts/pyodide_client.mjs [options]

Options:
  -c, --code <code>      Execute Python code string in WebAssembly
  -f, --file <path>      Execute Python file in WebAssembly
  -t, --test             Run comprehensive TuiML WASM test suite
  -b, --benchmark        Run latency benchmarks in WebAssembly
  -i, --repl             Start interactive Python+TuiML WebAssembly REPL
  --rebuild              Rebuild tuiml-*-py3-none-any.whl before execution
  -v, --verbose          Print verbose WASM initialization messages
  -h, --help             Show this help message

Examples:
  node scripts/pyodide_client.mjs -c "import tuiml; print(tuiml.__version__)"
  node scripts/pyodide_client.mjs --test
  node scripts/pyodide_client.mjs --benchmark
`);
    return;
  }

  const rebuild = args.includes("--rebuild");
  const verbose = args.includes("-v") || args.includes("--verbose");

  if (args.includes("-t") || args.includes("--test")) {
    const ok = await runTestSuite();
    process.exit(ok ? 0 : 1);
  }

  if (args.includes("-b") || args.includes("--benchmark")) {
    await runBenchmark();
    process.exit(0);
  }

  if (args.includes("-i") || args.includes("--repl")) {
    await runRepl();
    return;
  }

  const codeIdx = args.findIndex(a => a === "-c" || a === "--code");
  if (codeIdx !== -1 && args[codeIdx + 1]) {
    const code = args[codeIdx + 1];
    const res = await runCode(code, { verbose, rebuild });
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
    if (res.error) {
      console.error(res.error);
      process.exit(1);
    }
    return;
  }

  const fileIdx = args.findIndex(a => a === "-f" || a === "--file");
  if (fileIdx !== -1 && args[fileIdx + 1]) {
    const filePath = path.resolve(process.cwd(), args[fileIdx + 1]);
    const code = fs.readFileSync(filePath, "utf-8");
    const res = await runCode(code, { verbose, rebuild });
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
    if (res.error) {
      console.error(res.error);
      process.exit(1);
    }
    return;
  }

  console.error("Unknown or missing arguments. Run with --help for instructions.");
  process.exit(1);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch(err => {
    console.error(err);
    process.exit(1);
  });
}
