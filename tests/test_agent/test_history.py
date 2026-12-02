import os
import json
import pytest
from pathlib import Path

from tuiml.agent.history import (
    get_session_trace,
    generate_python_script,
    export_jupyter_notebook
)

def test_history_parsing_and_generation(tmp_path):
    trace_path = tmp_path / "mcp.jsonl"
    
    # Write mock trace
    mock_events = [
        {"ts": "2026-01-01T10:00:00.000", "pid": 1234, "phase": "call", "tool": "tuiml_train", "args": {"algorithm": "RandomForestClassifier", "data": "iris"}},
        {"ts": "2026-01-01T10:00:05.000", "pid": 1234, "phase": "annotation", "text": "Testing history generation."},
        {"ts": "2026-01-01T10:00:10.000", "pid": 1234, "phase": "call", "tool": "tuiml_predict", "args": {"model_id": "123", "data": "iris_test"}}
    ]
    
    with open(trace_path, "w") as f:
        for event in mock_events:
            f.write(json.dumps(event) + "\n")
            
    # Test parsing
    trace = get_session_trace(trace_path=trace_path)
    assert len(trace) == 3
    assert trace[0]["tool"] == "tuiml_train"
    
    # Test python script generation
    script = generate_python_script(trace)
    assert "api.train" in script
    assert "RandomForestClassifier" in script
    assert "# Testing history generation." in script
    assert "api.predict" in script
    
    # Test notebook generation
    nb_path = tmp_path / "notebook.ipynb"
    export_jupyter_notebook(trace, str(nb_path))
    
    assert nb_path.exists()
    with open(nb_path, "r") as f:
        nb = json.load(f)
        
    assert "cells" in nb
    assert len(nb["cells"]) == 4 # Init cell + train + annotation + predict
    assert nb["cells"][2]["cell_type"] == "markdown"
    assert "Testing history generation.\n" in nb["cells"][2]["source"]
