# Pick: the best model for your own tasks

`omnillm fit` answers "**can** this model run here?". `omnillm pick` answers "**which** of the models I have is best for **my** tasks?", and, with `--suggest`, "**which models should I download?**". It runs your own prompts on every candidate and measures quality, speed and memory on your hardware.

```bash
omnillm pick --suite starter          # 6 built-in tasks, to try it
omnillm pick --suite my_tasks.jsonl   # your own tasks: that's where it pays off
```

```
Candidates (GTX 1650 4 GB, 15 GB RAM, context 4,096), suite: starter (6 cases)

  MODEL                   QUANT  PLACEMENT       MEMORY PASS PER TASK  TTFT TOK/S
  ollama/qwen2.5:7b       Q4_K_M GPU+CPU (17/28) 5.1 GB  6/6    1.4 s 86 ms  14.1 best quality
  ollama/granite4.2:3b    Q4_K_M GPU             2.9 GB  6/6    3.6 s 30 ms  51.9 best quality
  ollama/qwen3:4b         Q4_K_M GPU             3.4 GB  6/6   12.6 s 39 ms  43.4 best quality  (dominated)
> ollama/llama3.2:3b      Q4_K_M GPU             2.8 GB  5/6    0.4 s 32 ms  54.9
  ollama/phi4-mini:latest Q4_K_M GPU             3.3 GB  5/6    0.4 s 34 ms  44.3 (dominated)
  ollama/phi3:latest      Q4_0   GPU+CPU (26/32) 4.0 GB  5/6    0.4 s 60 ms  33.0 (dominated)
  ollama/llama3.1:latest  Q4_K_M GPU+CPU (18/32) 5.6 GB  5/6    1.4 s 91 ms  13.5 (dominated)
  ollama/moondream:latest Q4_0   GPU             2.9 GB  2/6    0.2 s 18 ms 110.2 fastest

Not measured:
  ollama/nomic-embed-text:latest: embedding model (can't chat)

Recommended (balanced): ollama/llama3.2:3b. 5/6 is within the tie margin (+/-1) of the best (ollama/qwen2.5:7b, 6/6), and it is 3.5x faster.
Pass counts within 1 of each other are within the noise of a 6-case suite. PER TASK, the speed used for ranking, is the median time to answer a case; TTFT and TOK/S come from the benchmark. Memory is the fit estimate (~ when the file size is estimated).
```
*(Real output on a GTX 1650 with Ollama and the built-in `starter` suite. qwen3:4b scores 6/6 too, but it reasons before answering: 12.6 s per task.)*

Measuring never downloads anything: every request is sent with `local_files_only`, so a model that isn't installed shows up as "not downloaded". Downloads happen only in the explicit [`--suggest --pull`](#suggesting-models-to-download) step.

## How it works

1. **Candidates.** By default, your [aliases](backends.md#omnillmtoml-named-backends-and-model-aliases) (in config order), then every model installed on your Ollama backends, without duplicates. Or name them: `--models coder,ollama/qwen2.5:7b`. Models on other OpenAI-compatible servers are only included through aliases or `--models`, since such a server may list hundreds of hosted models. Embedding models are skipped.
2. **Fit.** Each candidate goes through [`fit`](fit.md) at `--context` (default 4,096). Models that don't fit are skipped. The rest run with the GPU layer count `fit` computed: Ollama `num_gpu`, llama.cpp `n_gpu_layers`. For an installed Ollama model, the installed quant is the one analysed; for a llama.cpp alias, it's the alias's `filename`. Models served by another server (OpenAI-compatible backends) can't be judged by this machine's memory, so they aren't filtered and their memory shows as `?`.
3. **Load check.** One short request per candidate, which also warms the model up. A candidate that fails here (not downloaded, out of memory, server down) is listed under "Not measured" with the reason, and the run continues.
4. **Suite.** Your [JSONL suite](harness.md#jsonl-suites) runs at temperature 0 with a fixed seed. Alias presets (such as `top_p` or `max_tokens`) still apply, and per-case `options` override everything. An alias's fallbacks are never used, so a fallback never stands in for the model being measured.
5. **Benchmark.** `--bench-runs` (default 3) streamed generations of `--bench-tokens` (default 128). TTFT and decode tokens/sec are medians. A thinking model's reasoning tokens (Ollama `thinking`, OpenAI-compatible `reasoning_content`) count as generated tokens.
6. **Rank.** Candidates no other candidate beats on all three of passes, speed and memory form the Pareto front. Dominated ones are marked `(dominated)`. Then one model is recommended according to `--prefer`.

**Speed means time per task:** the median time a candidate took to answer a case of your suite (the `PER TASK` column). That's what you wait for, and it counts how much a model writes: a thinking model such as qwen3 may generate 30 tokens/sec but reason for a minute before answering, so it ranks as slow. TTFT and TOK/S come from the benchmark and are shown for information.

## Choosing: `--prefer`, the tie margin and `--min-pass`

Small suites are noisy. With 6 cases, 6/6 against 5/6 is not good evidence that one model is better. `pick` treats pass counts within **about one standard error** of each other as tied: `floor(sqrt(cases / 2))` cases. That's 1 case for 6, 2 for 12, 5 for 50 and 7 for 100. The output always says what margin it used.

| `--prefer` | Recommends |
|---|---|
| `balanced` (default) | The fastest model (time per task) whose pass count is within the tie margin of the best, so you don't wait longer for a difference the suite can't measure |
| `quality` | The model with the most passes (exact ties go to the faster one). The explanation names any much faster model within the margin |
| `speed` | The fastest model that clears `--min-pass` |

`--min-pass` (default `0.5`, also accepts `50%`): a model that passes less than this share of your suite is never recommended. If no model reaches it, `pick` says so, names the best one, and recommends nothing.

More cases give a smaller margin relative to the suite size and a more reliable ranking. 20–50 cases that look like your real work beat a handful of trivia questions.

## Suggesting models to download

```bash
omnillm pick --suite tasks.jsonl --suggest                                # preview: what's worth downloading
omnillm pick --suite tasks.jsonl --suggest --pull --disk-budget 20GB      # download, measure, clean up
```

`--suggest` adds popular models (Ollama library tags, from [`omnillm/core/catalog.py`](../omnillm/core/catalog.py), the same list as `omnillm fit`'s compatibility matrix) that aren't installed and that would run well here:

- `fit` says they fit at `--context`, sized from the file the default tag downloads
- on a machine with a GPU, models that would run at close to CPU speed are left out: those that would run from system RAM only, and dense models with less than half their layers on the GPU (MoE models stay in, since only a few experts run per token)
- on a machine without one, models above 8.5B active parameters are left out (MoE models with few active parameters stay in)

On its own, `--suggest` is a **preview**: it lists the suggestions with their download sizes and the free disk space, and suggests a `--disk-budget`. Nothing is downloaded and nothing is measured.

With **`--pull --disk-budget SIZE`**:

1. The largest suggestions that fit in the budget are chosen (the most capable models first). `--max-candidates` caps the total.
2. `pick` shows what it will download and asks before starting (`--yes` skips the question; without a terminal, `--yes` is required). If the Ollama server runs on this machine, `pick` checks its model folder (`$OLLAMA_MODELS` or `~/.ollama/models`) has room for the downloads plus 2 GB.
3. Each model is pulled with progress. The budget is re-checked with real sizes as downloads finish, and each download is analysed again by `fit` from its real metadata; one that doesn't fit after all is skipped.
4. Downloads are measured with your installed models.
5. **Downloads that don't win are removed** (`--keep` keeps them). The winner is kept. Models you had before the run are never removed. If you interrupt the run, nothing is removed and `pick` prints the `ollama rm` command for what it downloaded.

Catalog sizes are approximate (what the default tag downloaded when the list was last updated). Updating the list is a one-line change to the catalog.

## Saving the winner

```bash
omnillm pick --suite tasks.jsonl --save-alias best
omnillm chat --model best
```

`--save-alias NAME` appends the recommended model to your `omnillm.toml` (the config in effect, else `./omnillm.toml`). It records the context and GPU layer count it was measured with, and the alias presets it ran with. Without `--save-alias`, the output prints the TOML to paste. Names that already exist are refused, and the file is restored if the result wouldn't load.

## Options

| Flag | Default | |
|---|---|---|
| `--suite PATH` | (required) | JSONL test cases ([format](harness.md#jsonl-suites)), or `starter`: [6 built-in mixed tasks](../omnillm/harness/suites/starter.jsonl) (facts, arithmetic, JSON extraction, classification, a regex, a tool call). A good template for your own |
| `--models A,B,...` | aliases + installed Ollama models | Candidates: aliases or `backend/model` refs |
| `--prefer` | `balanced` | `quality`, `balanced` or `speed` |
| `--context N` | 4096 | Context every candidate runs with (and `fit` checks) |
| `--kv-cache` | `f16` | KV cache type, for `fit`'s memory estimate |
| `--vram GB` / `--ram GB` / `--unified` | detected | Memory to plan for instead of the detected one ([as in `fit`](fit.md#gpus-it-cant-detect-and-hardware-you-dont-have)). Needed for AMD and Intel GPUs: otherwise `pick` sees no GPU and runs every model on the CPU |
| `--min-pass SHARE` | 0.5 | Minimum share of passes for a recommendation |
| `--max-candidates N` | all | Measure only the first N candidates that fit |
| `--bench-tokens N` / `--bench-runs N` | 128 / 3 | Benchmark length and repetitions |
| `--dry-run` | | Show the candidates and `fit`'s verdicts; measure nothing |
| `--save-alias NAME` | | Save the recommendation as an alias |
| `--json` | | The full report: every candidate's numbers, failed case names, the margin and the reason |
| `--markdown` | | GitHub-flavored Markdown report ready to share in an issue or post (cannot be combined with `--json`). Only the report goes to stdout, so `> results.md` works; progress and the alias message go to stderr |
| `--suggest` | | Add catalog models that fit and aren't installed (a preview without `--pull`) |
| `--pull` | | With `--suggest`: download the suggestions, measure them, remove the ones that don't win |
| `--disk-budget SIZE` | (required with `--pull`) | The most `--pull` may download, e.g. `20GB` or `500MB` |
| `--keep` | | With `--pull`: keep downloads that don't win |
| `-y`, `--yes` | | With `--pull`: don't ask before downloading |

Each candidate takes roughly its suite time plus a few seconds of benchmark. Progress and an estimate of the time left go to stderr. The first model can take much longer to load from a cold disk cache; slow loads are shown separately and don't skew the estimate. Use `--dry-run` first to see what would run, and `--max-candidates` to cap it.

## From Python

```python
from omnillm import LocalLLMManager, PickHarness
from omnillm.harness.eval import EvalHarness
from omnillm.harness.pick import discover_candidates

manager = LocalLLMManager.from_config()
harness = PickHarness(manager)
candidates = harness.plan(discover_candidates(manager), context_length=8192)
report = harness.run(
    candidates, EvalHarness.load_jsonl_suite("tasks.jsonl"), context_length=8192, prefer="quality"
)
print(report.format_table())
print(report.recommended.ref if report.recommended else report.reason)
```

## Limits

- **Memory is `fit`'s estimate, not a measurement.** It's exact for GGUF files whose sizes are known and estimated (`~`) otherwise.
- **Only NVIDIA and Apple Silicon GPUs are detected.** On an AMD or Intel GPU, pass `--vram`: without it, `pick` plans for the CPU and tells Ollama to use no GPU layers (`num_gpu` 0).
- **GPU layer counts come from the free VRAM when `pick` starts.** Close other GPU apps first. VRAM held by models a local Ollama has loaded counts as free, because Ollama unloads idle models when the next one needs the room (`pick` says when it does this). Between candidates, Ollama swaps models the same way.
- **Pass/fail only.** Open-ended tasks (summaries, rewriting) need a check you can express as a regex, JSON Schema, JSON values or a tool call. An LLM judge is planned after v1.
- **Suggestions come from a short curated list** of Ollama models, not all of Hugging Face, and only Ollama backends can download them. To try any other model, pull it yourself (or point an alias at it) and run `pick` again.

---

[← Back to README](../README.md)
