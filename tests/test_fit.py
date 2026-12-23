import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from omnillm import LocalLLMManager, OpenAICompatibleAdapter
from omnillm.adapters.llamacpp_adapter import LlamaCPPAdapter
from omnillm.adapters.ollama_adapter import OllamaAdapter
from omnillm.core import fit as fit_module
from omnillm.core.errors import InvalidRequestError
from omnillm.core.fit import alias_snippet, analyze_model_fit, pull_quant, resolve_fit_target
from omnillm.core.hardware import HardwareProfile
from tests.gguf_writer import llama_like
from tests.test_model_info import LLAMA_32_3B, FakeHub, hub_client

HW = HardwareProfile(
    "Linux",
    "6.8",
    "x86_64",
    8,
    32.0,
    28.0,
    gpu_name="GPU",
    gpu_count=1,
    total_vram_gb=8.0,
    free_vram_gb=7.5,
    has_cuda=True,
)


class FakeOllama:
    def __init__(self, installed: dict[str, dict[str, Any]]):
        self.installed = installed

    def show(self, model: str) -> Any:
        if model not in self.installed:
            error = Exception("missing")
            error.status_code = 404  # type: ignore[attr-defined]
            raise error
        return SimpleNamespace(modelinfo=self.installed[model], details=SimpleNamespace(quantization_level="Q4_K_M"))

    def list(self) -> Any:
        return SimpleNamespace(models=[SimpleNamespace(model=m, size=2_000_000_000) for m in self.installed])


def gguf_hub() -> FakeHub:
    return FakeHub(
        {"Llama-Q8_0.gguf": 3_400_000_000, "Llama-Q4_K_M.gguf": llama_like()},
        model_api={"gguf": {"total": 3_212_749_888}},
    )


def manager_with_aliases() -> LocalLLMManager:
    manager = LocalLLMManager()
    manager.register_backend("llama.cpp", lambda: LlamaCPPAdapter(llama_factory=object, hub_download=lambda **_: ""))
    manager.register_backend("box", lambda: OllamaAdapter(client=FakeOllama({"llama3.2:3b": LLAMA_32_3B})))
    manager.register_backend("remote", lambda: OpenAICompatibleAdapter("http://remote:1234"))
    manager.register_alias(
        "coder", backend="llama.cpp", model="org/Llama-GGUF", filename="Llama-Q4_K_M.gguf", n_ctx=8192
    )
    manager.register_alias("boxed", backend="box", model="llama3.2:3b", n_ctx=2048)
    manager.register_alias("hosted", backend="remote", model="qwen3-8b")
    return manager


def test_local_gguf_file(tmp_path: Path):
    path = tmp_path / "x-Q4_K_M.gguf"
    path.write_bytes(llama_like())

    assert resolve_fit_target(str(path)).info.source == "gguf-file"


def test_alias_to_llamacpp_reads_the_hf_repo_and_remembers_file_and_context():
    target = resolve_fit_target("coder", manager=manager_with_aliases(), hf_client=hub_client(gguf_hub()))

    assert target.info.source == "huggingface-gguf"
    assert target.preferred_quant_file == "Llama-Q4_K_M.gguf"
    assert target.context_length == 8192


def test_alias_to_ollama_backend_uses_that_backends_client():
    target = resolve_fit_target("boxed", manager=manager_with_aliases())

    assert target.info.source == "ollama"
    assert target.context_length == 2048


def test_alias_to_openai_backend_is_estimated_with_explanation():
    target = resolve_fit_target("hosted", manager=manager_with_aliases())

    assert target.info.source == "estimated"
    assert "served by backend 'remote'" in target.info.notes[0]


def test_bare_names_use_installed_ollama_models_then_estimates():
    client = FakeOllama({"llama3.2:3b": LLAMA_32_3B})

    assert resolve_fit_target("llama3.2:3b", ollama_client=client).info.source == "ollama"
    assert resolve_fit_target("mistral:7b", ollama_client=client).info.source == "estimated"


def test_offline_never_touches_the_network():
    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network used")

    client = httpx.Client(transport=httpx.MockTransport(explode), base_url="https://hub.test")

    assert resolve_fit_target("org/Model-8B-GGUF", offline=True, hf_client=client).info.source == "estimated"


def test_unreachable_hub_falls_back_to_estimates_with_a_note():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    client = httpx.Client(transport=httpx.MockTransport(refuse), base_url="https://hub.test")

    info = resolve_fit_target("org/Model-8B-GGUF", hf_client=client).info
    assert info.source == "estimated" and "Cannot reach Hugging Face" in info.notes[0]


def test_analyze_alias_notes_the_aliases_own_quant():
    rec = analyze_model_fit("coder", manager=manager_with_aliases(), hardware=HW, hf_client=hub_client(gguf_hub()))

    assert rec.context_length == 8192
    assert rec.notes[0].startswith("Alias 'coder' uses Q4_K_M:")


def test_pull_downloads_the_recommended_or_chosen_quant(monkeypatch: pytest.MonkeyPatch):
    downloads: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        fit_module,
        "download_hf_files",
        lambda repo, files, revision="main", progress=None: (
            downloads.append((repo, files)) or Path("/cache") / files[0]
        ),
    )
    rec = analyze_model_fit("org/Llama-GGUF", hardware=HW, hf_client=hub_client(gguf_hub()))

    path, result = pull_quant(rec)
    chosen_path, chosen = pull_quant(rec, "q4_k_m")

    assert result.quant == rec.recommended_quant == "Q8_0"
    assert downloads == [("org/Llama-GGUF", ("Llama-Q8_0.gguf",)), ("org/Llama-GGUF", ("Llama-Q4_K_M.gguf",))]
    assert chosen.quant == "Q4_K_M" and chosen_path == Path("/cache/Llama-Q4_K_M.gguf")
    with pytest.raises(InvalidRequestError, match="Choose from: Q8_0, Q4_K_M"):
        pull_quant(rec, "IQ1_S")

    snippet = alias_snippet(rec, result)
    assert snippet.splitlines()[0] == "[models.llama]"
    assert 'filename = "Llama-Q8_0.gguf"' in snippet and "n_gpu_layers = -1" in snippet


def test_pull_rejects_non_hf_sources():
    rec = analyze_model_fit("mistral:7b", hardware=HW, offline=True)

    with pytest.raises(InvalidRequestError, match="--pull needs a Hugging Face GGUF repo"):
        pull_quant(rec)


def test_save_alias_appends_valid_config_and_rejects_duplicates(tmp_path: Path):
    from omnillm.core.config import load_config
    from omnillm.core.fit import save_alias, select_result

    rec = analyze_model_fit("org/Llama-3.2-GGUF", hardware=HW, hf_client=hub_client(gguf_hub()))
    result = select_result(rec, "Q4_K_M")
    config = tmp_path / "omnillm.toml"
    config.write_text(
        'default_backend = "ollama"\n\n[models.fast]\nmodel = "ollama/llama3.2:3b"'
    )  # no trailing newline

    save_alias(rec, result, "llama-3.2", config)

    loaded = load_config(config)
    assert {a.name for a in loaded.aliases} == {"fast", "llama-3.2"}
    alias = next(a for a in loaded.aliases if a.name == "llama-3.2")
    assert (alias.backend, alias.model, alias.options["filename"]) == (
        "llama.cpp",
        "org/Llama-3.2-GGUF",
        "Llama-Q4_K_M.gguf",
    )
    assert '[models."llama-3.2"]' in config.read_text()  # dotted names are quoted, not nested tables

    with pytest.raises(InvalidRequestError, match="already exists"):
        save_alias(rec, result, "llama-3.2", config)
    with pytest.raises(InvalidRequestError, match="must not contain"):
        save_alias(rec, result, "a/b", config)

    fresh = tmp_path / "new.toml"
    save_alias(rec, result, "smol", fresh)
    assert [a.name for a in load_config(fresh).aliases] == ["smol"]


def test_save_alias_refuses_non_hf_sources(tmp_path: Path):
    from omnillm.core.fit import save_alias

    rec = analyze_model_fit("mistral:7b", hardware=HW, offline=True)
    with pytest.raises(InvalidRequestError, match="--save-alias needs a Hugging Face GGUF repo"):
        save_alias(rec, rec.results[0], "m", tmp_path / "x.toml")
    assert not (tmp_path / "x.toml").exists()


def test_cli_pull_save_alias_and_errors_are_ascii(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
):
    from omnillm.__main__ import _handle_fit, build_parser

    rec = analyze_model_fit("org/Llama-GGUF", hardware=HW, hf_client=hub_client(gguf_hub()))
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: rec)
    monkeypatch.setattr("omnillm.core.hardware.detect_hardware", lambda: HW)

    def fake_download(repo, files, revision="main", progress=None):
        if progress:
            progress(files[0])
        return Path("/cache") / files[0]

    monkeypatch.setattr(fit_module, "download_hf_files", fake_download)
    config = tmp_path / "omnillm.toml"
    config.write_text('default_backend = "ollama"\n')
    parser = build_parser()

    _handle_fit(parser.parse_args(["fit", "org/Llama-GGUF", "--pull", "--save-alias", "smol", "--config", str(config)]))
    captured = capsys.readouterr()
    assert captured.out.isascii() and captured.err.isascii()
    assert "Downloading Llama-Q8_0.gguf" in captured.err
    assert "Q8_0 downloaded to" in captured.out and "Saved alias 'smol'" in captured.out

    # Errors: a duplicate alias, an unknown quant, conflicting memory flags.
    for argv in (
        ("org/Llama-GGUF", "--pull", "--save-alias", "smol", "--config", str(config)),
        ("org/Llama-GGUF", "--pull", "--quant", "IQ1_S"),
        ("org/Llama-GGUF", "--vram", "8", "--unified"),
    ):
        with pytest.raises(SystemExit):
            _handle_fit(parser.parse_args(["fit", *argv]))
        captured = capsys.readouterr()
        assert captured.out.isascii() and captured.err.isascii()
        assert "Error: " in captured.err


def test_cli_emit_ollama_and_llama_server_modes_and_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from omnillm.__main__ import _handle_fit, build_parser
    from omnillm.core.hardware import HardwareProfile, recommend_model_fit

    parser = build_parser()
    monkeypatch.setattr("omnillm.core.hardware.detect_hardware", lambda: HW)

    # 1. Full GPU fit (n_gpu_layers == -1): Ollama omits num_gpu, llama-server emits -ngl all.
    full_gpu_rec = analyze_model_fit(
        "org/Llama-GGUF", context_length=8192, hardware=HW, hf_client=hub_client(gguf_hub())
    )
    assert full_gpu_rec.recommended is not None and full_gpu_rec.recommended.n_gpu_layers == -1
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: full_gpu_rec)

    _handle_fit(parser.parse_args(["fit", "org/Llama-GGUF", "--context", "8192", "--emit", "ollama"]))
    out = capsys.readouterr().out
    assert out.isascii()
    assert "FROM hf.co/org/Llama-GGUF:Q8_0\nPARAMETER num_ctx 8192" in out
    assert "PARAMETER num_gpu" not in out

    _handle_fit(parser.parse_args(["fit", "org/Llama-GGUF", "--context", "8192", "--emit", "llama-server"]))
    out = capsys.readouterr().out
    assert out.isascii()
    assert "llama-server -hf org/Llama-GGUF:Q8_0 -c 8192 -ngl all" in out
    assert "-ctk" not in out

    # 2. Partial GPU offload + quantized KV cache (q8_0) + --json.
    small_gpu_hw = HardwareProfile("Linux", "6.8", "x86_64", 8, 32.0, 28.0, "GTX 1650", 1, 4.0, 3.6, False, True)
    partial_rec = recommend_model_fit(
        "unsloth/Qwen3-8B-GGUF",
        context_length=8192,
        param_count_b=8.0,
        hardware=small_gpu_hw,
        kv_cache_type="q8_0",
    )
    partial_rec.repo = "unsloth/Qwen3-8B-GGUF"
    partial_rec.source = "huggingface-gguf"
    assert partial_rec.recommended is not None
    assert partial_rec.recommended.n_gpu_layers is not None and partial_rec.recommended.n_gpu_layers > 0
    expected_layers = partial_rec.recommended.n_gpu_layers
    expected_quant = partial_rec.recommended.quant
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: partial_rec)

    _handle_fit(
        parser.parse_args(
            ["fit", "unsloth/Qwen3-8B-GGUF", "--context", "8192", "--kv-cache", "q8_0", "--emit", "ollama"]
        )
    )
    out = capsys.readouterr().out
    assert out.isascii()
    assert f"FROM hf.co/unsloth/Qwen3-8B-GGUF:{expected_quant}" in out
    assert "PARAMETER num_ctx 8192" in out
    assert f"PARAMETER num_gpu {expected_layers}" in out
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in out

    _handle_fit(
        parser.parse_args(
            [
                "fit",
                "unsloth/Qwen3-8B-GGUF",
                "--context",
                "8192",
                "--kv-cache",
                "q8_0",
                "--emit",
                "llama-server",
                "--json",
            ]
        )
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["emit"] == (
        f"llama-server -hf unsloth/Qwen3-8B-GGUF:{expected_quant} -c 8192 -ngl {expected_layers} -fa on -ctk q8_0 -ctv q8_0"
    )

    # 3. After --pull, emit uses the downloaded local file path.
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: full_gpu_rec)
    monkeypatch.setattr(
        fit_module,
        "download_hf_files",
        lambda repo, files, revision="main", progress=None: Path("/cache") / files[0],
    )
    _handle_fit(parser.parse_args(["fit", "org/Llama-GGUF", "--pull", "--emit", "ollama", "--json"]))
    pulled = json.loads(capsys.readouterr().out)
    expected_path = str(Path("/cache") / "Llama-Q8_0.gguf")
    assert pulled["emit"].startswith(f"FROM {expected_path}\nPARAMETER num_ctx 8192")

    # 4. Local GGUF file uses the file path directly for both runtimes.
    local_rec = recommend_model_fit("model.gguf", context_length=4096, param_count_b=3.0, hardware=HW)
    local_rec.source = "gguf-file"
    assert local_rec.recommended is not None
    local_rec.recommended.files = ("/tmp/local-model.gguf",)
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: local_rec)
    _handle_fit(parser.parse_args(["fit", "/tmp/local-model.gguf", "--emit", "ollama", "--json"]))
    assert json.loads(capsys.readouterr().out)["emit"] == "FROM /tmp/local-model.gguf\nPARAMETER num_ctx 4096"
    _handle_fit(parser.parse_args(["fit", "/tmp/local-model.gguf", "--emit", "llama-server", "--json"]))
    assert json.loads(capsys.readouterr().out)["emit"] == "llama-server -m /tmp/local-model.gguf -c 4096 -ngl all"


def _emit_rec(info_kwargs: dict[str, Any]) -> Any:
    from omnillm.core.hardware import recommend_model_fit
    from omnillm.core.model_info import ModelInfo, estimated_architecture

    info = ModelInfo(architecture=estimated_architecture(8.0, None), **info_kwargs)
    return recommend_model_fit(info.name, context_length=8192, hardware=HW, info=info)


def test_emit_installed_ollama_model_uses_its_name_and_rejects_llama_server():
    from omnillm.core.fit import emit_fit_config
    from omnillm.core.model_info import QuantOption

    rec = _emit_rec(
        {"name": "qwen2.5:7b", "source": "ollama", "quants": [QuantOption("Q4_K_M", 4_700_000_000, installed=True)]}
    )
    assert emit_fit_config(rec, rec.recommended, "ollama").startswith("FROM qwen2.5:7b\nPARAMETER num_ctx 8192")
    with pytest.raises(InvalidRequestError, match="use --emit ollama"):
        emit_fit_config(rec, rec.recommended, "llama-server")


@pytest.mark.parametrize("runtime", ["ollama", "llama-server"])
def test_emit_rejects_sources_without_a_gguf(runtime: str):
    from omnillm.core.fit import emit_fit_config

    safetensors = _emit_rec({"name": "Qwen/Qwen3-8B", "source": "huggingface", "repo": "Qwen/Qwen3-8B"})
    estimated = _emit_rec({"name": "llama3", "source": "estimated"})
    for rec in (safetensors, estimated):
        with pytest.raises(InvalidRequestError, match="needs a Hugging Face GGUF repo"):
            emit_fit_config(rec, rec.recommended, runtime)


def test_emit_makes_a_relative_gguf_path_absolute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from omnillm.core.fit import emit_fit_config
    from omnillm.core.model_info import QuantOption

    monkeypatch.chdir(tmp_path)
    rec = _emit_rec(
        {
            "name": "m.gguf",
            "source": "gguf-file",
            "quants": [QuantOption("Q4_K_M", 4_700_000_000, ("models/m.gguf",), installed=True)],
        }
    )
    expected = str(tmp_path / "models" / "m.gguf")
    assert emit_fit_config(rec, rec.recommended, "ollama").startswith(f"FROM {expected}\n")
    assert emit_fit_config(rec, rec.recommended, "llama-server").startswith(f"llama-server -m {expected} ")


def test_cli_emit_error_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from omnillm.__main__ import _handle_fit, build_parser

    rec = _emit_rec({"name": "Qwen/Qwen3-8B", "source": "huggingface", "repo": "Qwen/Qwen3-8B"})
    monkeypatch.setattr("omnillm.core.hardware.detect_hardware", lambda: HW)
    monkeypatch.setattr(fit_module, "analyze_model_fit", lambda *args, **kwargs: rec)
    with pytest.raises(SystemExit) as exit_info:
        _handle_fit(build_parser().parse_args(["fit", "Qwen/Qwen3-8B", "--emit", "llama-server"]))
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert err.isascii() and err.startswith("Error: --emit llama-server needs a Hugging Face GGUF repo")
