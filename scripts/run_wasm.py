#!/usr/bin/env python3
"""Python entrypoint for TuiML WebAssembly (Pyodide) client.

Delegates to scripts/pyodide_client.mjs using Node.js.

Examples:
    python scripts/run_wasm.py -c "import tuiml; print(tuiml.__version__)"
    python scripts/run_wasm.py -f my_script.py
    python scripts/run_wasm.py --test
    python scripts/run_wasm.py --benchmark
    python scripts/run_wasm.py --repl
"""

import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_SCRIPT = REPO_ROOT / "scripts" / "pyodide_client.mjs"

def main():
    if not CLIENT_SCRIPT.exists():
        print(f"Error: {CLIENT_SCRIPT} not found.", file=sys.stderr)
        sys.exit(1)

    cmd = ["node", str(CLIENT_SCRIPT)] + sys.argv[1:]
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        sys.exit(proc.returncode)
    except FileNotFoundError:
        print("Error: 'node' executable not found in PATH. Node.js is required to run the Pyodide WebAssembly client.", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(0)

if __name__ == "__main__":
    main()
