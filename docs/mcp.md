# MCP server

`omnillm mcp` exposes four read-only tools over stdio. Tools can read model metadata and query configured backends. They never download model weights or run models.

| Tool | JSON result |
|---|---|
| `detect_hardware()` | The host's CPU, RAM, and GPU profile |
| `fit_model(model, context_length=4096, kv_cache="f16")` | Fit analysis for a model reference, including recommended quantization and placement |
| `list_models()` | Configured aliases with fallbacks and the models reported by backends, as in `omnillm models --json` |
| `pick_candidates(context_length=4096)` | Candidate fit plan for configured aliases and installed Ollama models, as in `omnillm pick --dry-run` |

## Install

```bash
pip install "omni-local-llm[mcp]"
# Or install the CLI in an isolated environment
uv tool install "omni-local-llm[mcp]"
```

Use `omni-local-llm[mcp,ollama]` to include the Ollama backend.

## Connect a client

```bash
claude mcp add --transport stdio omnillm -- omnillm mcp
```

For a client that uses an `mcpServers` JSON configuration, add this entry.

```json
{
  "mcpServers": {
    "omnillm": {
      "command": "omnillm",
      "args": ["mcp"]
    }
  }
}
```

Use the absolute path to `omnillm` if the client cannot find it on `PATH`. Pass `--config /path/to/omnillm.toml` after `mcp` to use a specific [backend and alias configuration](backends.md).

---

[← Back to README](../README.md)
