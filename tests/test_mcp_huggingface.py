"""Tests for Hugging Face MCP tools, resources, and templates in TuiML."""

import asyncio
import json
import pytest
from unittest.mock import MagicMock

from tuiml.agent.tools import SPECS, execute_tool, get_workflow_tools
from tuiml.agent.mcp.server import create_server, MCP_AVAILABLE


@pytest.mark.skipif(not MCP_AVAILABLE, reason="mcp 2.x not available")
class TestMCPHuggingFaceIntegration:
    """Tests for Hugging Face tools and resources within TuiML MCP server."""

    def test_specs_contain_hf_tools(self):
        """Verify all Hugging Face tools are registered in SPECS."""
        spec_names = {s.name for s in SPECS}
        expected = {
            "tuiml_neural_list_hf_models",
            "tuiml_hf_generate_image",
            "tuiml_hf_vlm_analyze",
            "tuiml_hf_vqa",
            "tuiml_hf_text_generate",
            "tuiml_hf_embed_text",
            "tuiml_hf_embed_image",
            "tuiml_hf_zero_shot_classify",
            "tuiml_hf_transcribe_audio",
            "tuiml_hf_clip_match",
        }
        assert expected.issubset(spec_names), f"Missing tools: {expected - spec_names}"

    def test_workflow_tools_expose_hf(self):
        """Verify workflow tools dict includes HF tools with valid schemas."""
        tools = get_workflow_tools()
        assert "tuiml_hf_generate_image" in tools
        assert "tuiml_hf_text_generate" in tools
        assert "tuiml_hf_embed_text" in tools
        assert "tuiml_hf_embed_image" in tools
        assert "tuiml_hf_zero_shot_classify" in tools
        assert "tuiml_hf_transcribe_audio" in tools
        assert "tuiml_hf_clip_match" in tools
        assert "tuiml_hf_vlm_analyze" in tools
        assert "tuiml_hf_vqa" in tools
        assert "tuiml_neural_list_hf_models" in tools

    def test_server_creation_and_tool_registration(self):
        """Verify create_server registers tools and handles request handlers."""
        server = create_server()
        assert server is not None
        assert "tools/list" in server._request_handlers or "tools/call" in server._request_handlers

    def test_mcp_resources_list(self):
        """Verify on_list_resources lists the Hugging Face resources."""
        server = create_server()
        handler_entry = server._request_handlers.get("resources/list")
        assert handler_entry is not None

        ctx = MagicMock()
        params = MagicMock()
        result = asyncio.run(handler_entry.handler(ctx, params))

        uris = {str(r.uri) for r in result.resources}
        assert "tuiml://huggingface/models" in uris
        assert "tuiml://huggingface/cache" in uris

    def test_mcp_resources_templates(self):
        """Verify on_list_resource_templates includes tuiml://huggingface/{category}."""
        server = create_server()
        handler_entry = server._request_handlers.get("resources/templates/list")
        assert handler_entry is not None

        ctx = MagicMock()
        params = MagicMock()
        result = asyncio.run(handler_entry.handler(ctx, params))

        templates = [t.uri_template for t in result.resource_templates]
        assert "tuiml://huggingface/{category}" in templates

    def test_mcp_read_hf_models_resource(self):
        """Verify reading tuiml://huggingface/models returns catalog JSON."""
        server = create_server()
        handler_entry = server._request_handlers.get("resources/read")
        assert handler_entry is not None

        ctx = MagicMock()
        params = MagicMock()
        params.uri = "tuiml://huggingface/models"

        result = asyncio.run(handler_entry.handler(ctx, params))
        assert len(result.contents) == 1
        data = json.loads(result.contents[0].text)
        assert "models" in data
        assert data["count"] >= 5
        names = [m["name"] for m in data["models"]]
        assert "sentence-transformers/all-MiniLM-L6-v2" in names
        assert "runwayml/stable-diffusion-v1-5" in names

    def test_mcp_read_hf_cache_resource(self):
        """Verify reading tuiml://huggingface/cache returns cache info."""
        server = create_server()
        handler_entry = server._request_handlers.get("resources/read")
        assert handler_entry is not None

        ctx = MagicMock()
        params = MagicMock()
        params.uri = "tuiml://huggingface/cache"

        result = asyncio.run(handler_entry.handler(ctx, params))
        assert len(result.contents) == 1
        data = json.loads(result.contents[0].text)
        assert "cached_hub_models" in data
        assert "local_checkpoints" in data
        assert isinstance(data["cached_hub_models"], list)

    def test_mcp_read_unknown_resource(self):
        """Verify reading an invalid URI returns a structured error."""
        server = create_server()
        handler_entry = server._request_handlers.get("resources/read")

        ctx = MagicMock()
        params = MagicMock()
        params.uri = "tuiml://huggingface/unknown_category"

        result = asyncio.run(handler_entry.handler(ctx, params))
        assert len(result.contents) == 1
        data = json.loads(result.contents[0].text)
        assert "error" in data


class TestHFToolExecution:
    """Direct execution tests for HF tools."""

    def test_embed_text_tool_success(self):
        """Verify tuiml_hf_embed_text generates embeddings."""
        res = execute_tool(
            "tuiml_hf_embed_text",
            texts=["Hello world", "Testing Hugging Face embeddings in TuiML"],
            model="sentence-transformers/all-MiniLM-L6-v2",
        )
        assert res["status"] == "success"
        assert res["n_samples"] == 2
        assert res["embedding_dim"] == 384
        assert len(res["embeddings"]) == 2
        assert len(res["embeddings"][0]) == 384

    def test_embed_text_tool_validation_error(self):
        """Verify tuiml_hf_embed_text validates arguments."""
        res = execute_tool("tuiml_hf_embed_text", texts=[])
        assert res["status"] == "error"
        assert "texts" in res["error"]

    def test_text_generate_tool_validation(self):
        """Verify tuiml_hf_text_generate validates prompt argument."""
        res = execute_tool("tuiml_hf_text_generate")
        assert res["status"] == "error"

    def test_vlm_analyze_tool_validation(self):
        """Verify tuiml_hf_vlm_analyze rejects missing or nonexistent file."""
        res = execute_tool("tuiml_hf_vlm_analyze", image_path="/nonexistent/image.png")
        assert res["status"] == "error"
        assert "image_path" in res["error"]

    def test_vqa_tool_validation(self):
        """Verify tuiml_hf_vqa rejects missing file or question."""
        res_no_img = execute_tool("tuiml_hf_vqa", question="What color is the car?")
        assert res_no_img["status"] == "error"

        res_no_q = execute_tool("tuiml_hf_vqa", image_path="/nonexistent/image.png")
        assert res_no_q["status"] == "error"

    def test_generate_image_tool_validation(self):
        """Verify tuiml_hf_generate_image rejects missing prompt."""
        res = execute_tool("tuiml_hf_generate_image")
        assert res["status"] == "error"
        assert "prompt" in res["error"]

    def test_list_hf_models_tool(self):
        """Verify tuiml_neural_list_hf_models filtering."""
        res_all = execute_tool("tuiml_neural_list_hf_models")
        assert res_all["status"] == "success"
        assert len(res_all["models"]) >= 5

        res_img = execute_tool("tuiml_neural_list_hf_models", modality="image")
        assert res_img["status"] == "success"
        assert all(m["modality"] == "image" for m in res_img["models"])

    def test_embed_image_tool_validation(self):
        """Verify tuiml_hf_embed_image argument validation."""
        res_empty = execute_tool("tuiml_hf_embed_image", image_paths=[])
        assert res_empty["status"] == "error"
        assert "image_paths" in res_empty["error"]

        res_missing = execute_tool("tuiml_hf_embed_image", image_paths=["/nonexistent.png"])
        assert res_missing["status"] == "error"

    def test_zero_shot_classify_tool_validation(self):
        """Verify tuiml_hf_zero_shot_classify argument validation."""
        res_no_text = execute_tool("tuiml_hf_zero_shot_classify", candidate_labels=["a", "b"])
        assert res_no_text["status"] == "error"

        res_no_labels = execute_tool("tuiml_hf_zero_shot_classify", texts=["hello"])
        assert res_no_labels["status"] == "error"

    def test_transcribe_audio_tool_validation(self):
        """Verify tuiml_hf_transcribe_audio argument validation."""
        res = execute_tool("tuiml_hf_transcribe_audio", audio_path="/nonexistent_audio.wav")
        assert res["status"] == "error"
        assert "Audio file not found" in res["error"]

    def test_clip_match_tool_validation(self):
        """Verify tuiml_hf_clip_match argument validation."""
        res_no_img = execute_tool("tuiml_hf_clip_match", queries=["cat", "dog"])
        assert res_no_img["status"] == "error"

        res_no_q = execute_tool("tuiml_hf_clip_match", image_path="/nonexistent.png")
        assert res_no_q["status"] == "error"

    def test_load_hf_dataset(self):
        """Verify load_hf_dataset loads and subsamples from hub."""
        from tuiml.datasets import load_hf_dataset

        ds = load_hf_dataset("cornell-movie-review-data/rotten_tomatoes", split="test", max_samples=10)
        assert ds.n_samples == 10
        assert ds.y is not None
        assert len(ds.feature_names) >= 1
