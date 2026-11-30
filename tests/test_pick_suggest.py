import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from omnillm import LocalLLMManager, OpenAICompatibleAdapter
from omnillm.adapters.ollama_adapter import OllamaAdapter
from omnillm.core.catalog import MODEL_CATALOG, CatalogModel
from omnillm.core.errors import InvalidRequestError
from omnillm.core.hardware import QuantFitStatus, recommend_model_fit, suggest_models_for_hardware
from omnillm.harness import pick_suggest
from omnillm.harness.pick import PickHarness
from omnillm.harness.pick_suggest import (
    download_candidates,
    free_disk_gb,
    parse_size_gb,
    remove_downloads,
    select_downloads,
    suggest_candidates,
)
from tests.test_pick import ALL_RIGHT, HW, ONE_WRONG, SIZES_B, SUITE, Clock, FakeOllamaServer, run_cli, write_suite

TEST_CATALOG = (
    CatalogModel("tiny:135m", 0.135, "test model", 0.09, suggest=False),
    CatalogModel("fresh:3b", 3.0, "small and good", 2.0),
    CatalogModel("bulky:8b", 8.0, "bigger, partial offload", 5.0),
    CatalogModel("huge:70b", 70.0, "doesn't fit", 43.0),
)
PARAMS_B = {**SIZES_B, **{m.name: m.params_b for m in TEST_CATALOG}}


def catalog_fit(ref: str, *, context_length: int, manager: Any, hardware: Any, kv_cache_type: str):
    """fit after a download: estimated from the model's size (the fake server has no GGUF metadata)."""
    model = manager.resolve(ref).model
    return recommend_model_fit(model, context_length, param_count_b=PARAMS_B.get(model, 3.0), hardware=hardware)


class DownloadingOllama(FakeOllamaServer):
    """A fake Ollama server that can also pull library models (in two layers) and delete models."""

    def __init__(self, clock: Clock, models: dict[str, dict[str, Any]], library: dict[str, dict[str, Any]]):
        super().__init__(clock, models)
        self.library = library
        self.pulled: list[str] = []
        self.deleted: list[str] = []
        self.undeletable: set[str] = set()

    def pull(self, model: str, *, stream: bool = False) -> Iterator[dict[str, Any]]:
        assert stream
        spec = self.library[model]
        if spec.get("pull_error"):
            raise self.ResponseError(500, spec["pull_error"])
        yield {"status": "pulling manifest"}
        for digest in ("sha256:a", "sha256:b"):
            for done in (0, 500_000_000, 1_000_000_000):
                self.clock.now += 1.0
                yield {"status": f"pulling {digest}", "digest": digest, "completed": done, "total": 1_000_000_000}
        self.pulled.append(model)
        self.models[model] = spec

    def delete(self, model: str) -> dict[str, Any]:
        if model in self.undeletable:
            raise self.ResponseError(500, "permission denied")
        self.deleted.append(model)
        self.models.pop(model)
        return {"status": "success"}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    from omnillm.harness import benchmark as benchmark_module

    fake = Clock()
    monkeypatch.setattr(benchmark_module.time, "perf_counter", fake)
    return fake


def library() -> dict[str, dict[str, Any]]:
    return {
        "fresh:3b": {"answers": ALL_RIGHT, "tps": 30.0},
        "bulky:8b": {"answers": ONE_WRONG, "tps": 8.0},
        "huge:70b": {"answers": ALL_RIGHT, "tps": 1.0},
    }


def server_and_manager(clock: Clock, installed: dict[str, dict[str, Any]] | None = None):
    models = {"small:1b": {"answers": ONE_WRONG, "tps": 60.0}} if installed is None else installed
    server = DownloadingOllama(clock, dict(models), library())
    return server, LocalLLMManager({"ollama": OllamaAdapter(client=server)})


# --------------------------------------------------------------------- catalog


def test_catalog_entries_are_complete_and_shared_with_the_fit_matrix():
    names = [m.name for m in MODEL_CATALOG]
    assert len(names) == len(set(names))
    assert all(":" in m.name and m.download_gb > 0 and m.params_b > 0 for m in MODEL_CATALOG)
    assert [s["model"] for s in suggest_models_for_hardware(HW)] == names  # one list for fit and pick


# ------------------------------------------------------------------ suggesting


def test_suggestions_skip_installed_unfit_and_hidden_models_largest_first(clock: Clock):
    _, manager = server_and_manager(clock, {"fresh:3b": {}})
    suggestions = suggest_candidates(manager, HW, catalog=TEST_CATALOG)

    assert [c.ref for c in suggestions] == ["ollama/bulky:8b"]  # fresh is installed, huge doesn't fit
    [bulky] = suggestions
    assert (bulky.installed, bulky.download_gb, bulky.suggested, bulky.status) == (False, 5.0, True, "pending")
    assert bulky.quant is not None and bulky.quant.quant == "Q4_K_M" and not bulky.memory_exact
    assert bulky.quant.status == QuantFitStatus.PARTIAL  # sized from the 5 GB download: doesn't fit 4 GB of VRAM

    _, manager = server_and_manager(clock, {})
    assert [c.ref for c in suggest_candidates(manager, HW, catalog=TEST_CATALOG)] == [
        "ollama/bulky:8b",
        "ollama/fresh:3b",
    ]


def test_existing_candidates_are_not_suggested_again(clock: Clock):
    _, manager = server_and_manager(clock, {})
    harness = PickHarness(manager, hardware=HW, analyze=catalog_fit)
    existing = harness.plan(["ollama/fresh:3b"])
    assert [c.ref for c in suggest_candidates(manager, HW, existing, catalog=TEST_CATALOG)] == ["ollama/bulky:8b"]


def test_no_cpu_only_suggestions_on_a_gpu_machine_and_no_big_ones_without_a_gpu(clock: Clock):
    _, manager = server_and_manager(clock, {})
    tiny_gpu = replace(HW, total_vram_gb=0.5, free_vram_gb=0.4)  # everything would run from system RAM
    assert suggest_candidates(manager, tiny_gpu, catalog=TEST_CATALOG) == []

    cpu_only = replace(HW, has_cuda=False, gpu_name=None, total_vram_gb=0.0, free_vram_gb=0.0, total_ram_gb=64.0)
    moe = CatalogModel("moe:30b-a3b", 30.0, "MoE", 18.0, active_b=3.0)  # 3B active: fine on a CPU
    dense = CatalogModel("dense:14b", 14.0, "dense", 9.0)  # fits in 64 GB, but 14B active is too slow on a CPU
    catalog = (*TEST_CATALOG, moe, dense)
    suggested = [c.target.model for c in suggest_candidates(manager, cpu_only, catalog=catalog)]
    assert suggested == ["moe:30b-a3b", "bulky:8b", "fresh:3b"]


def test_suggest_needs_an_ollama_backend():
    manager = LocalLLMManager({"lmstudio": OpenAICompatibleAdapter("http://127.0.0.1:1")}, default_backend="lmstudio")
    with pytest.raises(InvalidRequestError, match="needs an Ollama backend"):
        suggest_candidates(manager, HW, catalog=TEST_CATALOG)


def test_select_downloads_takes_the_largest_that_fit_the_budget(clock: Clock):
    _, manager = server_and_manager(clock, {})
    suggestions = suggest_candidates(manager, HW, catalog=TEST_CATALOG)  # bulky (5 GB), fresh (2 GB)
    assert select_downloads(suggestions, 4.0) == 2.0  # bulky doesn't fit; the smaller one still does
    assert [(c.target.model, c.status) for c in suggestions] == [("bulky:8b", "skipped"), ("fresh:3b", "pending")]
    assert "doesn't fit in the rest of --disk-budget" in suggestions[0].reason


# ------------------------------------------------------------------ downloading


def test_download_rechecks_fit_and_accounts_real_sizes(clock: Clock):
    server, manager = server_and_manager(clock, {})
    server.library["fresh:3b"] = {**server.library["fresh:3b"], "pull_error": "connection reset"}
    harness = PickHarness(manager, hardware=HW, analyze=catalog_fit)
    candidates = suggest_candidates(manager, HW, catalog=TEST_CATALOG)
    lines: list[str] = []
    download_candidates(manager, candidates, budget_gb=10.0, hardware=HW, analyze=catalog_fit, progress=lines.append)

    bulky, fresh = candidates
    assert server.pulled == ["bulky:8b"]
    assert (bulky.downloaded, bulky.installed, bulky.status) == (True, True, "pending")
    assert fresh.status == "failed" and fresh.reason == "download failed: Ollama error: connection reset"
    assert lines[0] == "⬇️  [1/2] bulky:8b (~5.0 GB)"
    progress = [line.strip() for line in lines if "%" in line]
    # Measured against the expected 5 GB: finishing a layer is never reported as "100%".
    assert progress[0] == "0%  0.0/~5.0 GB" and progress[-1].startswith("40%  2.0/~5.0 GB")
    assert any("MB/s, about" in line for line in progress) and not any(p.startswith("100%") for p in progress)
    assert any(line.strip().startswith("done: 2.0 GB in") for line in lines)  # both layers summed

    report = harness.run(candidates, SUITE, bench_runs=1)
    assert report.recommended is bulky and bulky.passed == 2


def test_a_download_that_does_not_fit_after_all_is_skipped(clock: Clock):
    server, manager = server_and_manager(clock, {})
    candidates = suggest_candidates(manager, HW, catalog=TEST_CATALOG)

    def bigger_than_advertised(ref: str, **kwargs: Any):
        return recommend_model_fit(ref, kwargs["context_length"], param_count_b=200.0, hardware=kwargs["hardware"])

    download_candidates(manager, candidates, budget_gb=10.0, hardware=HW, analyze=bigger_than_advertised)
    assert all(c.downloaded and c.status == "skipped" for c in candidates)
    assert candidates[0].reason.startswith("downloaded, but doesn't fit after all")


def test_remove_downloads_keeps_the_winner_and_never_touches_installed_models(clock: Clock):
    server, manager = server_and_manager(clock)
    harness = PickHarness(manager, hardware=HW, analyze=catalog_fit)
    candidates = harness.plan(["ollama/small:1b"]) + suggest_candidates(manager, HW, catalog=TEST_CATALOG)
    download_candidates(manager, candidates, budget_gb=10.0, hardware=HW, analyze=catalog_fit)
    report = harness.run(candidates, SUITE, prefer="quality", bench_runs=1)
    small, bulky, fresh = candidates
    assert report.recommended is fresh  # the only 3/3

    removed, errors = remove_downloads(manager, candidates, report.recommended)
    assert removed == [bulky] and errors == []
    assert server.deleted == ["bulky:8b"] and "small:1b" in server.models and "fresh:3b" in server.models
    assert bulky.removed and not fresh.removed and not small.removed
    assert "(downloaded, removed)" in report.format_table() and "(downloaded)" in report.format_table()


def test_remove_downloads_reports_failures(clock: Clock):
    server, manager = server_and_manager(clock, {})
    server.undeletable.add("fresh:3b")
    candidates = suggest_candidates(manager, HW, catalog=TEST_CATALOG)
    download_candidates(manager, candidates, budget_gb=10.0, hardware=HW, analyze=catalog_fit)
    removed, errors = remove_downloads(manager, candidates, None)
    assert [c.target.model for c in removed] == ["bulky:8b"]
    assert [(c.target.model, error) for c, error in errors] == [("fresh:3b", "Ollama error: permission denied")]


def test_budget_is_rechecked_with_real_sizes(clock: Clock):
    server, manager = server_and_manager(clock, {})
    candidates = suggest_candidates(manager, HW, catalog=TEST_CATALOG)

    def real_size_8gb(ref: str, **kwargs: Any):
        fit = catalog_fit(ref, **kwargs)
        for result in fit.results:  # pretend Ollama reported an 8 GB file for each download
            result.installed, result.size_exact, result.weights_memory_gb = True, True, 8.0
        return fit

    download_candidates(manager, candidates, budget_gb=8.0, hardware=HW, analyze=real_size_8gb)
    assert server.pulled == ["bulky:8b"]  # bulky used ~8.6 GB, so fresh (2 GB) no longer fits the budget
    assert candidates[1].status == "skipped" and "--disk-budget" in candidates[1].reason


@pytest.mark.parametrize(
    ("text", "gb"), [("20GB", 20.0), ("20g", 20.0), ("500MB", 0.5), ("1.5TB", 1500.0), ("12", 12.0)]
)
def test_parse_size_gb(text: str, gb: float):
    assert parse_size_gb(text) == pytest.approx(gb)


@pytest.mark.parametrize("text", ["lots", "-5GB", "0"])
def test_parse_size_gb_rejects_nonsense(text: str):
    with pytest.raises(ValueError):
        parse_size_gb(text)


def test_free_disk_only_for_a_local_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    local = LocalLLMManager({"ollama": OllamaAdapter(client=object(), host="http://127.0.0.1:11434")})
    remote = LocalLLMManager({"ollama": OllamaAdapter(client=object(), host="gpu-box:11434")})
    free = free_disk_gb(local, "ollama")
    assert free is not None and free > 0
    assert free_disk_gb(remote, "ollama") is None


def test_adapter_download_and_delete(clock: Clock):
    server, _ = server_and_manager(clock, {})
    adapter = OllamaAdapter(client=server)
    updates: list[tuple[int, int]] = []
    adapter.download_model("fresh:3b", progress=lambda done, total: updates.append((done, total)))
    assert updates[0] == (0, 1_000_000_000) and updates[-1] == (2_000_000_000, 2_000_000_000)
    adapter.delete_model("fresh:3b")
    assert server.deleted == ["fresh:3b"] and "fresh:3b" not in server.models


# ------------------------------------------------------------------------- CLI


def run_suggest_cli(monkeypatch: pytest.MonkeyPatch, manager: LocalLLMManager, *argv: str) -> None:
    monkeypatch.setattr(pick_suggest, "MODEL_CATALOG", TEST_CATALOG)
    monkeypatch.setattr(pick_suggest, "analyze_model_fit", catalog_fit)
    monkeypatch.setattr(pick_suggest, "free_disk_gb", lambda *_: 500.0)
    run_cli(monkeypatch, manager, *argv)


def test_cli_suggest_previews_downloads_without_pulling(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock, {})  # a fresh machine: nothing installed
    run_suggest_cli(monkeypatch, manager, "pick", "--suite", str(write_suite(tmp_path)), "--suggest")
    out = capsys.readouterr().out
    assert "ollama/bulky:8b" in out and "download ~5.0 GB" in out and "download ~2.0 GB" in out
    assert "Suggested downloads: 2 model(s), ~7.0 GB (500 GB free)." in out
    assert "Download and measure them with: --pull --disk-budget 8GB" in out
    assert server.pulled == [] and server.calls == []


def test_cli_suggest_pull_downloads_measures_and_cleans_up(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock)
    run_suggest_cli(
        monkeypatch, manager, "pick", "--suite", str(write_suite(tmp_path)), "--suggest", "--pull",
        "--disk-budget", "6GB", "--yes", "--prefer", "quality", "--bench-runs", "1",
    )  # fmt: skip
    out, err = capsys.readouterr()
    # 6 GB: bulky (5 GB) first, then fresh (2 GB) no longer fits.
    assert server.pulled == ["bulky:8b"]
    assert "Will download (~5.0 GB, 500 GB free):" in err and "⬇️  [1/1] bulky:8b" in err
    assert "Recommended (quality): ollama/small:1b." in out  # small and bulky both pass 2/3; small is faster
    assert "Suggested, but not downloaded (over --disk-budget or --max-candidates): fresh:3b (~2.0 GB)" in out
    assert "🧹 Removed 1 downloaded model(s) that didn't win (~5.0 GB): bulky:8b" in err
    assert server.deleted == ["bulky:8b"] and "small:1b" in server.models


def test_cli_keep_and_json(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock)
    run_suggest_cli(
        monkeypatch, manager, "pick", "--suite", str(write_suite(tmp_path)), "--suggest", "--pull",
        "--disk-budget", "10GB", "-y", "--keep", "--json", "--bench-runs", "1", "--prefer", "quality",
    )  # fmt: skip
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert data["recommended"] == "ollama/fresh:3b"
    rows = {row["ref"]: row for row in data["candidates"]}
    assert rows["ollama/bulky:8b"]["downloaded"] and not rows["ollama/bulky:8b"]["removed"]
    assert rows["ollama/fresh:3b"]["suggested"] and rows["ollama/fresh:3b"]["download_gb"] == 2.0
    assert server.deleted == [] and "📦 Downloaded and kept: bulky:8b, fresh:3b" in err


def test_cli_pull_flag_errors(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock)
    suite = str(write_suite(tmp_path))
    for argv, message in [
        (["--pull", "--disk-budget", "5GB"], "--pull downloads suggested models: add --suggest"),
        (["--suggest", "--pull"], "--pull needs --disk-budget"),
    ]:
        with pytest.raises(SystemExit) as exit_info:
            run_suggest_cli(monkeypatch, manager, "pick", "--suite", suite, *argv)
        assert exit_info.value.code == 2 and message in capsys.readouterr().err
    assert server.pulled == []


def test_cli_pull_asks_first(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock)
    argv = ["pick", "--suite", str(write_suite(tmp_path)), "--suggest", "--pull", "--disk-budget", "10GB"]

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit) as exit_info:
        run_suggest_cli(monkeypatch, manager, *argv)
    assert exit_info.value.code == 2 and "add --yes" in capsys.readouterr().err

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    with pytest.raises(SystemExit) as exit_info:
        run_suggest_cli(monkeypatch, manager, *argv)
    assert exit_info.value.code == 1 and "Cancelled; nothing was downloaded." in capsys.readouterr().err
    assert server.pulled == []


def test_cli_refuses_when_the_disk_is_too_full(
    clock: Clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    server, manager = server_and_manager(clock)
    argv = ["pick", "--suite", str(write_suite(tmp_path)), "--suggest", "--pull", "--disk-budget", "10GB", "-y"]
    monkeypatch.setattr(pick_suggest, "MODEL_CATALOG", TEST_CATALOG)
    monkeypatch.setattr(pick_suggest, "free_disk_gb", lambda *_: 7.5)  # 7 GB of downloads + 2 GB spare > 7.5
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, manager, *argv)
    assert exit_info.value.code == 1 and "Not enough disk space" in capsys.readouterr().err
    assert server.pulled == []


def test_dense_models_mostly_on_the_cpu_are_not_suggested_but_moe_models_are(clock: Clock):
    _, manager = server_and_manager(clock, {})
    dense = CatalogModel("dense:14b", 14.0, "dense, few layers fit 4 GB of VRAM", 9.0)
    moe = CatalogModel("moe:16b-a3b", 16.0, "MoE, same placement, but only 3B active", 9.5, active_b=3.0)
    suggestions = {c.target.model: c for c in suggest_candidates(manager, HW, catalog=(*TEST_CATALOG, dense, moe))}
    assert "dense:14b" not in suggestions
    assert "moe:16b-a3b" in suggestions and suggestions["moe:16b-a3b"].quant.status == QuantFitStatus.PARTIAL  # type: ignore[union-attr]
    assert "bulky:8b" in suggestions  # dense, but more than half its layers are on the GPU
