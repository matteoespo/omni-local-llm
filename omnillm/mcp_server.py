"""Read-only hardware and model inspection over MCP."""

from typing import Any

from omnillm.core.fit import analyze_model_fit
from omnillm.core.hardware import detect_hardware
from omnillm.core.manager import LocalLLMManager
from omnillm.harness.pick import PickHarness, discover_candidates


def detect_hardware_tool() -> dict[str, Any]:
    return detect_hardware().to_dict()


def fit_model_tool(
    model: str, context_length: int = 4096, kv_cache: str = "f16", manager: LocalLLMManager | None = None
) -> dict[str, Any]:
    return analyze_model_fit(model, context_length=context_length, kv_cache_type=kv_cache, manager=manager).to_dict()


def list_models_tool(manager: LocalLLMManager | None = None) -> dict[str, Any]:
    if manager is None:
        manager = LocalLLMManager()
    models = manager.list_models()
    return {
        "aliases": [
            {"name": name, "target": target.ref, "fallbacks": list(target.fallbacks)}
            for name, target in manager.aliases.items()
        ],
        "models": [{"backend": backend, "model": model} for backend, model in models],
    }


def pick_candidates_tool(context_length: int = 4096, manager: LocalLLMManager | None = None) -> dict[str, Any]:
    if manager is None:
        manager = LocalLLMManager()
    candidates = PickHarness(manager).plan(discover_candidates(manager), context_length=context_length)
    return {"context_length": context_length, "candidates": [candidate.to_dict() for candidate in candidates]}


def create_server(manager: LocalLLMManager | None = None) -> Any:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("omnillm")
    read_only = ToolAnnotations(read_only_hint=True)

    @server.tool(annotations=read_only)
    def detect_hardware() -> dict[str, Any]:
        """Return the host's CPU, RAM, and GPU profile."""
        return detect_hardware_tool()

    @server.tool(annotations=read_only)
    def fit_model(model: str, context_length: int = 4096, kv_cache: str = "f16") -> dict[str, Any]:
        """Analyze which quantizations of a model reference fit the host."""
        return fit_model_tool(model, context_length=context_length, kv_cache=kv_cache, manager=manager)

    @server.tool(annotations=read_only)
    def list_models() -> dict[str, Any]:
        """List configured aliases and models reported by the backends."""
        return list_models_tool(manager=manager)

    @server.tool(annotations=read_only)
    def pick_candidates(context_length: int = 4096) -> dict[str, Any]:
        """Plan which model candidates fit the host without measuring them."""
        return pick_candidates_tool(context_length=context_length, manager=manager)

    return server


def run_mcp_server(manager: LocalLLMManager | None = None) -> None:
    create_server(manager).run()
