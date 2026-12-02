"""Unit and integration tests for the tuiml_peft_train MCP tool and LoRA flow."""

import pytest
from unittest.mock import MagicMock

from tuiml.agent.tools import SPECS, execute_tool, get_workflow_tools
from tuiml.agent.mcp.server import (
    create_server,
    MCP_AVAILABLE,
    _PROGRESS_TOOLS,
    _format_progress,
)


class TestMCPPeftIntegration:
    """Tests for tuiml_peft_train tool registration and schema."""

    def test_peft_tool_registered_in_specs(self):
        """Verify tuiml_peft_train is declared in the single source of truth."""
        spec_names = {s.name for s in SPECS}
        assert "tuiml_peft_train" in spec_names

    def test_peft_tool_in_workflow_tools(self):
        """Verify tuiml_peft_train is exposed in get_workflow_tools with valid schema."""
        tools = get_workflow_tools()
        assert "tuiml_peft_train" in tools
        schema = tools["tuiml_peft_train"]
        assert "description" in schema
        assert "inputSchema" in schema
        properties = schema["inputSchema"]["properties"]
        assert "dataset" in properties
        assert "task_type" in properties
        assert "lora_rank" in properties
        assert "lora_alpha" in properties
        assert "epochs" in properties
        assert "output_dir" in properties
        assert "dataset" in schema["inputSchema"]["required"]

    def test_generate_image_has_lora_parameters(self):
        """Verify tuiml_hf_generate_image accepts lora_path and lora_scale."""
        tools = get_workflow_tools()
        assert "tuiml_hf_generate_image" in tools
        props = tools["tuiml_hf_generate_image"]["inputSchema"]["properties"]
        assert "lora_path" in props
        assert "lora_scale" in props

    def test_peft_tool_rejects_missing_dataset(self):
        """Verify execute_tool('tuiml_peft_train') returns an error when dataset is omitted."""
        res = execute_tool("tuiml_peft_train")
        assert res["status"] == "error"
        assert "dataset" in res["error"]

    def test_progress_tools_includes_peft(self):
        """Verify tuiml_peft_train is wired for real-time MCP progress streaming."""
        assert "tuiml_peft_train" in _PROGRESS_TOOLS

    def test_format_progress_peft(self):
        """Verify formatting of PEFT progress notifications."""
        msg = _format_progress({
            "type": "peft_progress",
            "phase": "training",
            "epoch": 2,
            "total_epochs": 5,
            "loss": 0.034567,
        })
        assert "[PEFT Epoch 2/5]" in msg
        assert "loss=0.03457" in msg

        init_msg = _format_progress({
            "type": "peft_progress",
            "phase": "caching_latents",
            "epoch": 0,
            "total_epochs": 5,
            "loss": 0.0,
        })
        assert "[PEFT] Caching latents..." in init_msg

    @pytest.mark.skipif(not MCP_AVAILABLE, reason="mcp 2.x not available")
    def test_mcp_server_exposes_peft_tool(self):
        """Verify create_server registers tuiml_peft_train on the MCP server instance."""
        import asyncio
        server = create_server()
        assert server is not None
        handler_entry = server._request_handlers.get("tools/list")
        assert handler_entry is not None

        ctx = MagicMock()
        params = MagicMock()
        result = asyncio.run(handler_entry.handler(ctx, params))
        tool_names = {t.name for t in result.tools}
        assert "tuiml_peft_train" in tool_names
        assert "tuiml_hf_generate_image" in tool_names

    def test_peft_unsupported_task_type_returns_error(self):
        """Verify unsupported task_type fails cleanly."""
        res = execute_tool(
            "tuiml_peft_train",
            dataset="dummy/dataset",
            task_type="unknown_task",
        )
        assert res["status"] == "error"
        assert "Unsupported task_type" in res["error"]

