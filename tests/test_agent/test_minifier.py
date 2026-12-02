import os
import pytest
from unittest.mock import patch
from tuiml.agent.tools import get_workflow_tools, execute_tool

def test_minifier_toggles_with_env():
    # By default, minified is off
    with patch.dict(os.environ, {"TUIML_MCP_MINIFIED_SCHEMA": "0"}):
        tools = get_workflow_tools()
        # tuiml_plot plot_type should have enum
        plot_schema = tools["tuiml_plot"]["inputSchema"]["properties"]["plot_type"]
        assert "enum" in plot_schema
        assert len(plot_schema["description"]) > 100

    # Turn on minifier
    with patch.dict(os.environ, {"TUIML_MCP_MINIFIED_SCHEMA": "1"}):
        tools = get_workflow_tools()
        plot_schema = tools["tuiml_plot"]["inputSchema"]["properties"]["plot_type"]
        assert "enum" not in plot_schema
        assert "Call tuiml_docs" in plot_schema["description"]
        assert len(plot_schema["description"]) < 200

def test_execute_docs():
    # Should work regardless of environment variable
    result = execute_tool("tuiml_docs", target_tool="tuiml_plot")
    assert result["status"] == "success"
    docs = result["docs"]
    assert "inputSchema" in docs
    assert "enum" in docs["inputSchema"]["properties"]["plot_type"]

def test_execute_docs_invalid_tool():
    result = execute_tool("tuiml_docs", target_tool="invalid_tool_name_xyz")
    assert result["status"] == "error"
