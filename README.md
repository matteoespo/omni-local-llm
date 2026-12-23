<h1 align="center">omni-local-llm</h1>

<p align="center">
  <b>Which local model can your machine actually run?</b><br>
  Find out in one command, download the right file, and serve every local LLM behind one OpenAI-compatible API.
</p>

<p align="center">
  <a href="https://github.com/matteoespo/omni-local-llm/actions/workflows/ci.yml"><img src="https://github.com/matteoespo/omni-local-llm/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/matteoespo/omni-local-llm/actions/workflows/codeql.yml"><img src="https://github.com/matteoespo/omni-local-llm/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"></a>
  <a href="https://pypi.org/project/omni-local-llm/"><img src="https://img.shields.io/pypi/v/omni-local-llm?color=blue&label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/omni-local-llm/"><img src="https://img.shields.io/pypi/pyversions/omni-local-llm" alt="Python"></a>
  <a href="https://github.com/matteoespo/omni-local-llm/blob/main/LICENSE"><img src="https://img.shields.io/github/license/matteoespo/omni-local-llm?color=green" alt="License"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/matteoespo/omni-local-llm/main/docs/assets/demo.svg" width="100%" alt="Terminal demo: omnillm fit shows which quantization of Qwen3-8B fits a 4 GB GPU (UD-Q4_K_XL with 17 of 36 layers on the GPU), then downloads a small model with --pull --save-alias and runs it">
</p>

## Try it (no install)

```bash
# Which quant of this model fits my GPU, and how many layers go on it?
uvx omni-local-llm fit unsloth/Qwen3-8B-GGUF

# Download the recommendation and save it as an alias
uvx omni-local-llm fit unsloth/Qwen3-8B-GGUF --pull --save-alias qwen3
```

Then run it with the llama.cpp backend (`llama-cpp-python` compiles on first install):

```bash
pip install "omni-local-llm[llama-cpp]"
omnillm chat --model qwen3
```

`uvx` comes with [uv](https://docs.astral.sh/uv/). `pipx run omni-local-llm …` works too.

## What it does

### 1. `fit`: the right file for your hardware

Pass a Hugging Face repo, an installed Ollama model, or a `.gguf` file. `fit` reads the model's real architecture and file sizes (GGUF headers via HTTP range requests, so no download) and checks every quantization against your RAM and GPU:

- **KV cache from the real shape**, so grouped-query attention, MLA and `--kv-cache q8_0` are accounted for
- **Where it runs**: fully on GPU, Apple Silicon unified memory, **split GPU + CPU with a concrete `n_gpu_layers`**, CPU only, or not at all
- **MoE aware**: total vs. active parameters, with tips for keeping experts on CPU
- **`--pull` and `--save-alias`**: download the recommended quant and get a ready-to-run alias; or `--emit ollama|llama-server` for a ready-to-run Modelfile or `llama-server` command
- **Any GPU, or one you don't have**: NVIDIA and Apple Silicon are detected; for AMD, Intel or a planned purchase, pass `--vram 24 --ram 64` (or `--unified --ram 64` for a Mac)

Tested on a 4 GB GTX 1650: predicted VRAM was within 0.09–0.37 GB of measured use (always on the safe side), and every recommended layer count loaded. [See the measurements](https://github.com/matteoespo/omni-local-llm/blob/main/docs/fit.md#accuracy).

→ [Hardware fit docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/fit.md)

### 2. One API for every local server

Ollama, in-process llama.cpp, and **any OpenAI-compatible server** (vLLM, llama.cpp's `llama-server`, LM Studio, SGLang, KoboldCpp, MLX-LM, LocalAI) behind one interface. Name models once in `omnillm.toml`, and fall back automatically when a server is down:

```toml
[backends.lmstudio]
type = "openai"
base_url = "http://localhost:1234/v1"

[models.coder]
backend = "llama.cpp"
model = "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF"
filename = "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"
n_ctx = 8192
fallbacks = ["lmstudio/qwen2.5-coder-7b-instruct", "ollama/llama3.2:3b"]
```

`omnillm serve` then gives every tool you use one OpenAI-compatible endpoint, where `"model": "coder"` just works. Set `OMNILLM_API_KEY` to require a key, and API clients can only use models that are already downloaded.

→ [Backends & config](https://github.com/matteoespo/omni-local-llm/blob/main/docs/backends.md) · [API server](https://github.com/matteoespo/omni-local-llm/blob/main/docs/server.md)

### 3. A Python SDK for the fiddly parts

```python
from pydantic import BaseModel
from omnillm import LocalLLMManager, tool

manager = LocalLLMManager.from_config()          # reads omnillm.toml

class City(BaseModel):
    name: str
    country: str

city = manager.chat(model="coder", messages=[{"role": "user", "content": "Lyon is in France."}],
                    response_model=City).parsed   # schema enforced at the sampler

@tool
def get_weather(city: str) -> dict:
    """Get the current weather for a city."""
    return {"city": city, "temp_c": 21}

session = manager.create_session(model="coder")
print(session.act("What's the weather in Oslo?", tools=[get_weather]).content)  # runs the tool loop
```

Also streaming (sync and async), chat sessions with context-window pruning, vision inputs, and embeddings.

→ [SDK docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/sdk.md)

### 4. Benchmarks, evals and `pick` on your machine

```bash
omnillm pick --suite starter                         # try it: rank your installed models on 6 built-in tasks
omnillm pick --suite my_tasks.jsonl                  # which installed model is best for *your* tasks?
omnillm pick --suite my_tasks.jsonl --suggest --pull --disk-budget 20GB   # ...or worth downloading?
omnillm bench --targets coder,ollama/llama3.2:3b     # time to first token, tokens/sec
omnillm eval --model coder --suite my_tests.jsonl    # regex, JSON Schema, JSON value and tool-call checks
omnillm eval --model coder --needle                  # needle-in-a-haystack retrieval
```

<p align="center">
  <img src="https://raw.githubusercontent.com/matteoespo/omni-local-llm/main/docs/assets/pick-demo.svg" width="100%" alt="Terminal demo: omnillm pick --suite starter ranks 8 installed Ollama models on a GTX 1650. qwen2.5:7b, granite4.2:3b and qwen3:4b pass 6/6 (qwen3 takes 12.8 s per task because it reasons first); llama3.2:3b passes 5/6, within the noise margin, at 0.4 s per task and is recommended">
</p>

`pick` runs your suite and a short benchmark on every installed model that `fit` says will run, at the placement `fit` computed, and recommends one. Small suites are noisy, so pass counts within about one standard error count as ties. With `--suggest --pull`, it also downloads popular models that fit, within your disk budget, and removes the ones that don't win. → [Pick docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/pick.md) · [Harness docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/harness.md)

## How is this different from…?

- **Ollama / LM Studio / llama.cpp**: they run models. omnillm works *with* them, choosing the right file, putting several servers behind one API with fallbacks, and adding SDK features on top. It doesn't replace them.
- **LiteLLM**: a gateway for 100+ (mostly cloud) providers. omnillm is local-first: it knows your hardware and GGUF files, can download and run models in-process, and enforces structured output with grammars. If you mostly route between cloud APIs, use LiteLLM.
- **[llmfit](https://github.com/AlexsJones/llmfit)**: the popular way to browse which models fit your machine. It ranks the hundreds of models in its catalog, detects AMD, Intel and multi-GPU setups (`fit` handles several NVIDIA cards, but not AMD or Intel yet: pass `--vram`), and has a TUI. `fit` answers for the one repo or file you name, from its actual file sizes and GGUF header, with an `n_gpu_layers` value per quant, and `pick` then measures how your installed models do on your tasks (llmfit's `bench --quality` scores models on its own built-in role tests; `pick` runs your suite). Use llmfit to find candidates and omnillm to choose between them.
- **[promptfoo](https://github.com/promptfoo/promptfoo)**: a general framework for testing prompts and models, which can also compare Ollama models on your test cases. `pick` is narrower and hardware-aware: it only considers models that fit, runs each at the placement `fit` computed, weighs quality against time per task and memory, and treats differences within a small suite's noise as ties.
- **[llm-checker](https://github.com/signerless/llm-checker)**: recommends Ollama models for your hardware, and its `calibrate` command runs your own JSONL prompts (exact, contains and regex checks) on models you list, to build a routing policy. It's the closest thing to `pick`. `pick` adds JSON Schema, JSON value and tool-call checks, chooses the candidates that fit by itself and runs each at a computed GPU/CPU split, treats small-suite differences as ties, and can download models to try within a disk budget.
- **"Can I run it?" calculators**: most estimate from parameter counts. [gguf-parser-go](https://github.com/gpustack/gguf-parser-go) reads GGUF headers like `fit` does and gives a detailed memory breakdown per file. `fit` reads the actual files and headers of the repo you name, accounts for your free VRAM, and downloads the file it recommends.

## Install

```bash
pip install "omni-local-llm[ollama,server]"   # or: uv pip install ...
```

| Extra | Adds |
|---|---|
| `ollama` | Ollama backend |
| `llama-cpp` | In-process llama.cpp backend and `fit --pull` (Hugging Face downloads) |
| `openai` | OpenAI-compatible servers (just `httpx`) |
| `server` | `omnillm serve` (FastAPI) |
| `eval` | JSON Schema checks in `omnillm eval` suites (`jsonschema`) |
| `mcp` | `omnillm mcp` (stdio MCP server) |
| `all` | Everything |

The core package depends only on `httpx`, and `fit` works without any extras. Requires Python 3.12+.

## Documentation

| | |
|---|---|
| [Hardware fit](https://github.com/matteoespo/omni-local-llm/blob/main/docs/fit.md) | Sources, KV cache, placement, `--pull`, `--save-alias`, SDK |
| [Backends & config](https://github.com/matteoespo/omni-local-llm/blob/main/docs/backends.md) | OpenAI-compatible servers, `omnillm.toml`, aliases, fallbacks |
| [Python SDK](https://github.com/matteoespo/omni-local-llm/blob/main/docs/sdk.md) | Chat, sessions, streaming, tools, structured outputs, embeddings, vision |
| [Pick](https://github.com/matteoespo/omni-local-llm/blob/main/docs/pick.md) | `omnillm pick`: rank models on your own tasks, `--prefer`, tie margin, `--suggest --pull`, `--save-alias` |
| [CLI](https://github.com/matteoespo/omni-local-llm/blob/main/docs/cli.md) | `chat`, `run`, `models`, `bench`, `eval`, `serve`, `fit`, `pick`, `mcp` |
| [API server](https://github.com/matteoespo/omni-local-llm/blob/main/docs/server.md) | OpenAI SDK and curl usage, errors, host check |
| [MCP server](https://github.com/matteoespo/omni-local-llm/blob/main/docs/mcp.md) | Read-only hardware, model fit, inventory, and candidate planning tools |
| [Docker deployment](https://github.com/matteoespo/omni-local-llm/blob/main/docs/docker.md) | Dockerfile, docker-compose, config mounting, host Ollama, security |
| [Benchmarks & evals](https://github.com/matteoespo/omni-local-llm/blob/main/docs/harness.md) | `BenchmarkHarness`, `EvalHarness`, `NeedleHarness` |
| [Architecture](https://github.com/matteoespo/omni-local-llm/blob/main/docs/architecture.md) | Module map, running tests |

## Roadmap

The live roadmap is in the pinned [Roadmap & feedback](https://github.com/matteoespo/omni-local-llm/issues/31) issue.

- [x] `omnillm pick`: rank the models that fit your machine on *your own* prompts (quality vs. speed vs. memory) ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/pick.md))
- [x] `omnillm pick --suggest`: suggest and download new models that fit, within a disk budget ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/pick.md#suggesting-models-to-download))
- [x] Server API keys, and turning off model downloads for HTTP requests ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/server.md#access-control))
- [ ] AMD ROCm / Intel GPU detection in `fit` ([#26](https://github.com/matteoespo/omni-local-llm/issues/26), in progress)
- [x] Docker image for the API server ([#32](https://github.com/matteoespo/omni-local-llm/issues/32)) ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/docker.md))
- [x] `fit` uses the VRAM of all NVIDIA GPUs ([#58](https://github.com/matteoespo/omni-local-llm/pull/58), [#59](https://github.com/matteoespo/omni-local-llm/pull/59))
- [x] Read-only MCP server, so coding agents can ask what fits and which models you have ([#64](https://github.com/matteoespo/omni-local-llm/issues/64)) ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/mcp.md))
- [x] `pick --markdown`, to share results as a Markdown table ([#62](https://github.com/matteoespo/omni-local-llm/issues/62)) ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/pick.md))
- [x] `fit --emit ollama|llama-server`: a ready-to-run Modelfile or `llama-server` command ([#63](https://github.com/matteoespo/omni-local-llm/issues/63)) ([docs](https://github.com/matteoespo/omni-local-llm/blob/main/docs/fit.md))
- [ ] Compare quants, KV cache types and context sizes on your own tasks (`pick --quants Q4_K_M,Q6_K`)
- [ ] Checks for open-ended tasks in `pick`: run the model's code against your asserts, and an LLM judge
- [ ] `pick --repeats N`, with a paired comparison between the top models instead of a fixed tie margin
- [ ] Compute the MoE expert offload (`--n-cpu-moe`) in `fit` and use it in `pick`

Ideas and bug reports are very welcome: [open an issue](https://github.com/matteoespo/omni-local-llm/issues/new/choose), ask in [Discussions](https://github.com/matteoespo/omni-local-llm/discussions), or pick up a [good first issue](https://github.com/matteoespo/omni-local-llm/labels/good%20first%20issue).

## Contributing

See the [Contributing Guide](https://github.com/matteoespo/omni-local-llm/blob/main/CONTRIBUTING.md) for setup, adding backend adapters, and submitting pull requests.

## License

MIT. See [LICENSE](https://github.com/matteoespo/omni-local-llm/blob/main/LICENSE).
