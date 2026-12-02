#!/usr/bin/env python3
"""Build a pure-Python WebAssembly/Pyodide compatible wheel for TuiML.

This wheel (tuiml-*-py3-none-any.whl) contains all pure-Python modules,
data files, and graceful fallbacks, with Pyodide-compatible dependencies
(numpy, scipy, pandas, joblib, matplotlib). It can be installed directly
in Pyodide via micropip.install() or unpacked in browser runtimes.
"""

import os
import sys
import zipfile
import hashlib
import base64
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TUIML_DIR = REPO_ROOT / "tuiml"
DIST_DIR = REPO_ROOT / "dist"
DIST_DIR.mkdir(exist_ok=True)

VERSION = "0.2.1.dev0"
DIST_NAME = f"tuiml-{VERSION}"
WHEEL_FILENAME = f"tuiml-{VERSION}-py3-none-any.whl"
WHEEL_PATH = DIST_DIR / WHEEL_FILENAME

METADATA_CONTENT = f"""Metadata-Version: 2.1
Name: tuiml
Version: {VERSION}
Summary: An open-source agentic ML ecosystem (Pyodide / WebAssembly build)
Home-page: https://tuiml.ai
Author: Nilesh Verma, Albert Bifet, Bernhard Pfahringer
Author-email: nilesh.verma@waikato.ac.nz
License: BSD-3-Clause
Classifier: Programming Language :: Python :: 3
Classifier: Operating System :: OS Independent
Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence
Requires-Python: >=3.10
Requires-Dist: numpy>=1.21.0
Requires-Dist: scipy>=1.7.0
Requires-Dist: pandas>=1.3.0
Requires-Dist: joblib>=1.0.0
Requires-Dist: matplotlib>=3.5.0
Provides-Extra: boosting
Requires-Dist: xgboost>=2.0.0; extra == "boosting"
Requires-Dist: catboost>=1.2.0; extra == "boosting"
Requires-Dist: lightgbm>=4.0.0; extra == "boosting"
Provides-Extra: server
Requires-Dist: fastapi>=0.100.0; extra == "server"
Requires-Dist: uvicorn>=0.23.0; extra == "server"
Requires-Dist: mcp>=2.0.0; extra == "server"

TuiML compiled for WebAssembly / Pyodide browser execution.
"""

WHEEL_CONTENT = """Wheel-Version: 1.0
Generator: tuiml-wasm-wheel-builder
Root-Is-Purelib: true
Tag: py3-none-any
"""

ENTRY_POINTS = """[console_scripts]
tuiml = tuiml.cli:main
"""

def hash_file(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

def build_wheel():
    print(f"Building {WHEEL_FILENAME}...")
    record_entries = []

    with zipfile.ZipFile(WHEEL_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Add all tuiml package files (excluding compiled .so and __pycache__)
        for root, dirs, files in os.walk(TUIML_DIR):
            dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
            for file in files:
                if file.endswith((".so", ".pyc", ".o", ".a", ".dylib")):
                    continue
                full_path = Path(root) / file
                arc_name = full_path.relative_to(REPO_ROOT).as_posix()
                data = full_path.read_bytes()
                zf.writestr(arc_name, data)
                record_entries.append((arc_name, hash_file(data), str(len(data))))

        # 2. Add dist-info files
        dist_info = f"{DIST_NAME}.dist-info"
        
        for name, content in [
            (f"{dist_info}/METADATA", METADATA_CONTENT),
            (f"{dist_info}/WHEEL", WHEEL_CONTENT),
            (f"{dist_info}/entry_points.txt", ENTRY_POINTS),
        ]:
            data = content.encode("utf-8")
            zf.writestr(name, data)
            record_entries.append((name, hash_file(data), str(len(data))))

        # 3. Add RECORD file
        record_content = "\n".join(
            f"{path},{h},{size}" for path, h, size in record_entries
        )
        record_content += f"\n{dist_info}/RECORD,,\n"
        zf.writestr(f"{dist_info}/RECORD", record_content.encode("utf-8"))

    size_kb = WHEEL_PATH.stat().st_size / 1024
    print(f"Successfully generated {WHEEL_PATH} ({size_kb:.1f} KB)")
    return WHEEL_PATH

if __name__ == "__main__":
    build_wheel()
