# Interactive CLI

Omni-Local-LLM provides a first-class command-line binary `omnillm` for interactive chat, one-shot prompt execution, model inspection, benchmarking, model selection, and serving:

```bash
# Try without installing (uv): uvx omni-local-llm <command> ...
omnillm --version   # the installed version, for bug reports

# 1. Interactive multi-turn chat (with /clear, /reset, /tokens, /system, /exit)
omnillm chat --backend ollama --model llama3

# Chat with context window pruning constraints
omnillm chat --model llama3 --max-turns 10 --max-tokens 2048

# 2. One-shot prompt execution (ideal for bash scripts and UNIX pipes)
omnillm run --model llama3 "Explain quantum computing in one sentence."
cat document.txt | omnillm run --model llama3 "Summarize the key points:"

# 3. List aliases and the models every backend reports
omnillm models
omnillm models --json   # same data as JSON, for scripts

# Use an alias from omnillm.toml, or any OpenAI-compatible server without a config
omnillm run --model coder "Write a Python function that reverses a string."
omnillm chat --base-url http://localhost:8080/v1 --model any
omnillm --config ./team.toml chat --model fast

# 4. Run performance benchmark (TTFT and throughput)
omnillm bench --backend ollama --model llama3 --runs 3
omnillm bench --targets coder,fast,ollama/llama3.2:3b   # compare aliases and refs side by side

# 5. Run model evaluations or Needle-In-A-Haystack retrieval test
omnillm eval --backend ollama --model llama3
omnillm eval --backend ollama --model llama3 --needle

# 6. Start the OpenAI-compatible FastAPI server
omnillm serve --host 127.0.0.1 --port 8000
OMNILLM_API_KEY=... omnillm serve --host 0.0.0.0 --allowed-host gpu-box   # require a bearer token
omnillm serve --api-key-file ./key --allow-downloads   # key from a file; let requests download models

# 7. Hardware auto-detection and smart fit quantization recommender
omnillm fit
omnillm fit unsloth/Qwen3-8B-GGUF --context 8192          # exact: real files + GGUF header
omnillm fit unsloth/Qwen3-8B-GGUF --pull                  # ...and download the recommended quant
omnillm fit llama3.2:3b --json                            # installed Ollama model
omnillm fit llama3.2:3b --emit ollama                     # ...as a Modelfile with num_ctx/num_gpu set
omnillm fit unsloth/Qwen3-32B-GGUF --vram 24 --ram 64     # AMD/Intel GPU, or hardware you don't have
omnillm fit unsloth/Qwen3-30B-A3B-GGUF --unified --ram 32 # a 32 GB Mac

# 8. Pick the best installed model for your own tasks (fit + eval suite + benchmark)
omnillm pick --suite starter --dry-run                   # which candidates fit, measure nothing
omnillm pick --suite starter                             # rank installed models on 6 built-in tasks
omnillm pick --suite my_tasks.jsonl --prefer quality --save-alias best
omnillm pick --suite my_tasks.jsonl --models coder,ollama/qwen2.5:7b --context 8192 --json
omnillm pick --suite my_tasks.jsonl --suggest            # models worth downloading, with sizes (preview)
omnillm pick --suite my_tasks.jsonl --suggest --pull --disk-budget 20GB   # download, measure, remove losers

# 9. Start the read-only stdio MCP server
omnillm mcp
```

`pick` is documented in [pick.md](pick.md).
See [MCP server setup](mcp.md) for installation and client configuration.

---

[← Back to README](../README.md)
