import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest

from omnillm import LocalLLMManager, mcp_server
from omnillm.__main__ import _handle_mcp, build_parser
from omnillm.core.types import ModelTarget
from omnillm.harness.pick import PickHarness


def test_detect_hardware_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = {"os_name": "Linux", "cpu_count": 8, "total_ram_gb": 32.0}
    monkeypatch.setattr(mcp_server, "detect_hardware", lambda: SimpleNamespace(to_dict=lambda: profile))

    assert mcp_server.detect_hardware_tool() == profile


def test_fit_model_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    result = {"model_name": "coder", "can_fit": True, "recommended_quant": "Q4_K_M"}
    analyze = Mock(return_value=SimpleNamespace(to_dict=lambda: result))
    monkeypatch.setattr(mcp_server, "analyze_model_fit", analyze)
    manager = LocalLLMManager(backends={})

    assert mcp_server.fit_model_tool("coder", context_length=8192, kv_cache="q8_0", manager=manager) == result
    assert mcp_server.fit_model_tool("coder") == result
    assert analyze.call_args_list == [
        call("coder", context_length=8192, kv_cache_type="q8_0", manager=manager),
        call("coder", context_length=4096, kv_cache_type="f16", manager=None),
    ]


def test_list_models_tool() -> None:
    manager = Mock(spec=LocalLLMManager)
    manager.aliases = {"coder": ModelTarget("ollama", "qwen2.5:7b", fallbacks=("ollama/llama3.2:3b",))}
    manager.list_models.return_value = [("ollama", "qwen2.5:7b"), ("ollama", "llama3.2:3b")]

    assert mcp_server.list_models_tool(manager) == {
        "aliases": [{"name": "coder", "target": "ollama/qwen2.5:7b", "fallbacks": ["ollama/llama3.2:3b"]}],
        "models": [{"backend": "ollama", "model": "qwen2.5:7b"}, {"backend": "ollama", "model": "llama3.2:3b"}],
    }
    manager.list_models.assert_called_once_with()


def test_pick_candidates_tool_only_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = Mock(spec=LocalLLMManager)
    refs = ["coder", "ollama/llama3.2:3b"]
    results = [{"ref": ref, "status": "pending", "downloaded": False} for ref in refs]
    harness = Mock(spec=PickHarness)
    harness.plan.return_value = [Mock(to_dict=Mock(return_value=result)) for result in results]
    create_harness = Mock(return_value=harness)
    discover = Mock(return_value=refs)
    monkeypatch.setattr(mcp_server, "PickHarness", create_harness)
    monkeypatch.setattr(mcp_server, "discover_candidates", discover)

    assert mcp_server.pick_candidates_tool(context_length=8192, manager=manager) == {
        "context_length": 8192,
        "candidates": results,
    }
    discover.assert_called_once_with(manager)
    create_harness.assert_called_once_with(manager)
    assert harness.method_calls == [call.plan(refs, context_length=8192)]
    assert manager.method_calls == []


def test_mcp_command_requires_sdk(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    args = build_parser().parse_args(["mcp"])
    assert args.subcommand == "mcp"
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)

    with pytest.raises(SystemExit) as error:
        _handle_mcp(args, LocalLLMManager(backends={}))

    assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "The MCP server requires optional dependencies: install omni-local-llm[mcp]\n"


def test_import_without_mcp_sdk() -> None:
    code = 'import sys; sys.modules["mcp"] = None; import omnillm.__main__; import omnillm.mcp_server'
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr


async def test_create_server_registers_read_only_tools() -> None:
    pytest.importorskip("mcp.server.mcpserver", exc_type=ImportError)
    server = mcp_server.create_server()

    tools = {tool.name: tool for tool in await server.list_tools()}
    assert tools.keys() == {"detect_hardware", "fit_model", "list_models", "pick_candidates"}
    assert all(tool.annotations and tool.annotations.read_only_hint for tool in tools.values())
    fit_schema = tools["fit_model"].input_schema
    assert fit_schema["required"] == ["model"]
    assert fit_schema["properties"].keys() == {"model", "context_length", "kv_cache"}
    assert fit_schema["properties"]["context_length"]["default"] == 4096
    assert fit_schema["properties"]["kv_cache"]["default"] == "f16"
    pick_properties = tools["pick_candidates"].input_schema["properties"]
    assert pick_properties.keys() == {"context_length"}
    assert pick_properties["context_length"]["default"] == 4096


def test_mcp_command_does_not_hide_unrelated_import_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", ModuleType("mcp.server.mcpserver"))

    def broken(manager: LocalLLMManager | None = None) -> None:
        raise ImportError("No module named 'ollama'")

    monkeypatch.setattr(mcp_server, "run_mcp_server", broken)

    with pytest.raises(ImportError, match="ollama"):
        _handle_mcp(build_parser().parse_args(["mcp"]), LocalLLMManager(backends={}))
