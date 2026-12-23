from unittest.mock import patch

from omnillm.core.hardware import (
    HardwareProfile,
    QuantFitStatus,
    detect_hardware,
    estimate_model_memory,
    parse_model_parameter_count,
    parse_nvidia_smi_output,
    recommend_model_fit,
    suggest_models_for_hardware,
)


def test_detect_hardware() -> None:
    hw = detect_hardware()
    assert isinstance(hw, HardwareProfile)
    assert hw.cpu_count >= 1
    assert hw.total_ram_gb > 0
    assert hw.available_ram_gb >= 0
    assert isinstance(hw.to_dict(), dict)
    assert len(hw.summary()) > 0


def test_parse_nvidia_smi_output_single_and_multi_gpu() -> None:
    assert parse_nvidia_smi_output("") is None
    assert parse_nvidia_smi_output("   \n\n") is None

    single = parse_nvidia_smi_output("NVIDIA GeForce RTX 3090, 24576, 23552\n")
    assert single is not None
    name, count, total_gb, free_gb = single
    assert name == "NVIDIA GeForce RTX 3090"
    assert count == 1
    assert total_gb == pytest.approx(24.0)
    assert free_gb == pytest.approx(23.0)

    dual = parse_nvidia_smi_output("NVIDIA GeForce RTX 3090, 24576, 23552\nNVIDIA GeForce RTX 3090, 24576, 22528\n")
    assert dual is not None
    name, count, total_gb, free_gb = dual
    assert name == "2x NVIDIA GeForce RTX 3090"
    assert count == 2
    assert total_gb == pytest.approx(48.0)
    assert free_gb == pytest.approx(45.0)

    mixed = parse_nvidia_smi_output("NVIDIA GeForce RTX 3090, 24576, 23552\nNVIDIA GeForce RTX 3060, 12288, 11264\n")
    assert mixed is not None
    name, count, total_gb, free_gb = mixed
    assert name == "NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3060"
    assert count == 2
    assert total_gb == pytest.approx(36.0)
    assert free_gb == pytest.approx(34.0)


def test_detect_hardware_sums_all_nvidia_gpus_and_notes_split_vram() -> None:
    smi_out = "NVIDIA GeForce RTX 3090, 24576, 23552\nNVIDIA GeForce RTX 3090, 24576, 23552\n"
    with (
        patch("omnillm.core.hardware.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("omnillm.core.hardware.subprocess.check_output", return_value=smi_out),
    ):
        hw = detect_hardware()

    assert hw.has_cuda is True
    assert hw.gpu_count == 2
    assert hw.gpu_name == "2x NVIDIA GeForce RTX 3090"
    assert hw.total_vram_gb == pytest.approx(48.0)
    assert hw.free_vram_gb == pytest.approx(46.0)

    rec = recommend_model_fit("llama-3.3-70b", context_length=4096, hardware=hw)
    assert rec.can_fit is True
    assert rec.best_target == QuantFitStatus.GPU_FULL
    assert any("split across 2 GPUs" in note for note in rec.notes)


def test_parse_model_parameter_count() -> None:
    assert parse_model_parameter_count("llama-3.1-8b") == 8.0
    assert parse_model_parameter_count("llama3:8b") == 8.0
    assert parse_model_parameter_count("llama-3.2-1b") == 1.0
    assert parse_model_parameter_count("llama-3.2-3b") == 3.0
    assert parse_model_parameter_count("llama-3.3-70b") == 70.0
    assert parse_model_parameter_count("phi-3-mini") == 3.8
    assert parse_model_parameter_count("mistral:7b") == 7.0
    assert parse_model_parameter_count("smollm:135m") == 0.135
    assert parse_model_parameter_count("smollm2:360m") == 0.36
    assert parse_model_parameter_count("mixtral-8x7b") is not None
    assert parse_model_parameter_count("unknown-random-model-xyz") is None
    # Bare family names use the default tag's size; "qwen3.6" must not fall through to "qwen3".
    assert parse_model_parameter_count("qwen3.6") == 35.5
    assert parse_model_parameter_count("qwen3.8") == 27.3
    assert parse_model_parameter_count("qwen3.5") == 9.0
    assert parse_model_parameter_count("qwen3") == 8.0
    assert parse_model_parameter_count("gemma4") == 7.5


def test_estimate_model_memory() -> None:
    # 8B model memory estimation
    total_fp16, w_fp16, kv_fp16 = estimate_model_memory(8.0, quant="FP16", context_length=4096)
    total_q8, w_q8, kv_q8 = estimate_model_memory(8.0, quant="Q8_0", context_length=4096)
    total_q4, w_q4, kv_q4 = estimate_model_memory(8.0, quant="Q4_K_M", context_length=4096)
    total_q2, w_q2, kv_q2 = estimate_model_memory(8.0, quant="Q2_K", context_length=4096)

    # Weights scale monotonically with quantization bitwidth
    assert w_fp16 > w_q8 > w_q4 > w_q2
    assert total_fp16 > total_q8 > total_q4 > total_q2

    # Higher context window increases KV cache
    total_4k, _, kv_4k = estimate_model_memory(8.0, quant="Q4_K_M", context_length=4096)
    total_8k, _, kv_8k = estimate_model_memory(8.0, quant="Q4_K_M", context_length=8192)
    assert kv_8k > kv_4k
    assert total_8k > total_4k


def test_recommend_model_fit_cuda_high_vram() -> None:
    # Mock RTX 4090 with 24 GB VRAM
    hw = HardwareProfile(
        os_name="Linux",
        os_release="6.8.0",
        architecture="x86_64",
        cpu_count=16,
        total_ram_gb=64.0,
        available_ram_gb=48.0,
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_count=1,
        total_vram_gb=24.0,
        free_vram_gb=23.0,
        has_cuda=True,
        is_apple_silicon=False,
    )

    rec = recommend_model_fit("llama-3.1-8b", context_length=4096, hardware=hw)
    assert rec.can_fit is True
    assert rec.best_target == QuantFitStatus.GPU_FULL
    assert rec.recommended_quant in ("Q8_0", "Q5_K_M", "Q4_K_M")
    assert "RTX 4090" in rec.format_table()


def test_recommend_model_fit_cuda_low_vram() -> None:
    # Mock GTX 1650 with 4 GB VRAM and 16 GB RAM
    hw = HardwareProfile(
        os_name="Linux",
        os_release="6.8.0",
        architecture="x86_64",
        cpu_count=8,
        total_ram_gb=16.0,
        available_ram_gb=12.0,
        gpu_name="NVIDIA GeForce GTX 1650",
        gpu_count=1,
        total_vram_gb=4.0,
        free_vram_gb=3.5,
        has_cuda=True,
        is_apple_silicon=False,
    )

    # 3B model fits in GPU VRAM
    rec3b = recommend_model_fit("llama-3.2-3b", hardware=hw)
    assert rec3b.can_fit is True
    assert rec3b.best_target == QuantFitStatus.GPU_FULL

    # 8B model doesn't fit in 4 GB VRAM: split between GPU and CPU with a concrete layer count
    rec8b = recommend_model_fit("llama-3.1-8b", hardware=hw)
    assert rec8b.can_fit is True
    assert rec8b.best_target == QuantFitStatus.PARTIAL
    assert rec8b.recommended_quant == "Q4_K_M"
    assert rec8b.recommended is not None
    assert 1 <= (rec8b.recommended.n_gpu_layers or 0) < 32


def test_recommend_model_fit_apple_silicon() -> None:
    # Mock Apple M3 Max with 64 GB Unified Memory
    hw = HardwareProfile(
        os_name="Darwin",
        os_release="23.4.0",
        architecture="arm64",
        cpu_count=14,
        total_ram_gb=64.0,
        available_ram_gb=50.0,
        gpu_name="Apple Silicon (Apple M3 Max)",
        gpu_count=1,
        total_vram_gb=48.0,
        free_vram_gb=37.5,
        has_cuda=False,
        is_apple_silicon=True,
    )

    rec70b = recommend_model_fit("llama-3.3-70b", hardware=hw)
    assert rec70b.can_fit is True
    assert rec70b.best_target == QuantFitStatus.METAL_UNIFIED
    assert rec70b.recommended_quant == "Q4_K_M"


def test_recommend_model_fit_oom() -> None:
    # Mock low-spec machine with 8 GB RAM and no GPU
    hw = HardwareProfile(
        os_name="Linux",
        os_release="6.8.0",
        architecture="x86_64",
        cpu_count=4,
        total_ram_gb=8.0,
        available_ram_gb=4.0,
        has_cuda=False,
        is_apple_silicon=False,
    )

    rec70b = recommend_model_fit("llama-3.3-70b", hardware=hw)
    assert rec70b.can_fit is False
    assert rec70b.best_target == QuantFitStatus.OOM


def test_suggest_models_for_hardware() -> None:
    hw = HardwareProfile(
        os_name="Linux",
        os_release="6.8.0",
        architecture="x86_64",
        cpu_count=8,
        total_ram_gb=16.0,
        available_ram_gb=10.0,
        has_cuda=False,
        is_apple_silicon=False,
    )

    suggestions = suggest_models_for_hardware(hw)
    assert len(suggestions) > 0
    # 135m should fit easily on 16GB RAM
    smollm = next(s for s in suggestions if "135m" in s["model"])
    assert smollm["can_fit"] is True
    # 70B should not fit on 16GB RAM
    llama70b = next(s for s in suggestions if "70b" in s["model"])
    assert llama70b["can_fit"] is False


# ---------------------------------------------------------------- real-metadata planning

from dataclasses import replace  # noqa: E402

import pytest  # noqa: E402

from omnillm.core.hardware import plan_placement  # noqa: E402
from omnillm.core.model_info import ModelInfo, QuantOption, architecture_from_gguf  # noqa: E402

GIB = 1024**3


def _gpu(vram: float = 4.0, free: float = 3.6, ram: float = 16.0, available: float = 12.0) -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        os_release="6.8",
        architecture="x86_64",
        cpu_count=8,
        total_ram_gb=ram,
        available_ram_gb=available,
        gpu_name="GPU",
        gpu_count=1,
        total_vram_gb=vram,
        free_vram_gb=free,
        has_cuda=True,
        is_apple_silicon=False,
    )


def _llama3b_info(quants: list[QuantOption], source: str = "huggingface-gguf") -> ModelInfo:
    arch = architecture_from_gguf(
        {
            "general.architecture": "llama",
            "general.parameter_count": 3_212_749_888,
            "llama.block_count": 28,
            "llama.embedding_length": 3072,
            "llama.attention.head_count": 24,
            "llama.attention.head_count_kv": 8,
            "llama.context_length": 131072,
        }
    )
    assert arch is not None
    return ModelInfo(
        name="org/Llama-3.2-3B-GGUF", architecture=arch, source=source, quants=quants, repo="org/Llama-3.2-3B-GGUF"
    )


def test_parse_moe_name_is_not_mistaken_for_dense_size():
    assert parse_model_parameter_count("mixtral-8x7b") == pytest.approx(8 * 7 * 0.83)
    assert parse_model_parameter_count("qwen3-30b-a3b") == 30.0


def test_plan_placement_tiers():
    hw = _gpu()
    assert plan_placement(2.0, 0.5, 0.5, 28, hw).status == QuantFitStatus.GPU_FULL

    partial = plan_placement(6.0, 1.0, 0.5, 32, hw)
    assert partial.status == QuantFitStatus.PARTIAL
    per_layer = 7.0 / 32
    assert partial.n_gpu_layers == int((3.6 * 0.95 - 0.5) // per_layer)
    assert not partial.warning

    tight = plan_placement(12.0, 1.0, 0.5, 32, _gpu(available=5.0))
    assert tight.status == QuantFitStatus.PARTIAL and "close other apps" in tight.warning

    cpu_only = HardwareProfile("Linux", "6.8", "x86_64", 8, 32.0, 30.0)
    assert plan_placement(10.0, 1.0, 0.5, 32, cpu_only).status == QuantFitStatus.CPU_RAM
    assert plan_placement(40.0, 1.0, 0.5, 32, cpu_only).status == QuantFitStatus.OOM

    mac = HardwareProfile("Darwin", "23", "arm64", 12, 32.0, 20.0, is_apple_silicon=True)
    assert plan_placement(20.0, 1.0, 0.5, 32, mac).status == QuantFitStatus.METAL_UNIFIED


def test_plan_placement_reserves_overhead_and_a_layer_on_each_extra_gpu():
    # 18.5 GB fits in 19 GB of usable VRAM on one card, but two cards each need a compute
    # buffer (0.5) and lose up to one layer (0.5) to whole-layer placement.
    one = _gpu(vram=24.0, free=20.0)
    two = replace(one, gpu_count=2)
    assert plan_placement(17.5, 0.5, 0.5, 36, one).status == QuantFitStatus.GPU_FULL

    split = plan_placement(17.5, 0.5, 0.5, 36, two)
    assert split.status == QuantFitStatus.PARTIAL
    per_layer = 18.0 / 36
    assert split.n_gpu_layers == int((20.0 * 0.95 - 2 * 0.5 - per_layer) // per_layer)


def test_exact_quants_recommend_best_full_gpu_option_capped_at_q8():
    quants = [
        QuantOption("F16", int(6.0 * GIB), ("m-F16.gguf",)),
        QuantOption("Q8_0", int(3.2 * GIB), ("m-Q8_0.gguf",)),
        QuantOption("Q4_K_M", int(1.9 * GIB), ("m-Q4_K_M.gguf",)),
    ]
    big_gpu = _gpu(vram=24.0, free=23.0, ram=64, available=60)

    rec = recommend_model_fit("org/Llama-3.2-3B-GGUF", 8192, hardware=big_gpu, info=_llama3b_info(quants))

    assert rec.recommended_quant == "Q8_0"  # F16 fits too, but Q8_0 is the cap
    assert rec.source == "huggingface-gguf"
    assert all(r.size_exact for r in rec.results)
    assert rec.recommended is not None and rec.recommended.files == ("m-Q8_0.gguf",)
    assert rec.recommended.kv_cache_memory_gb == pytest.approx(0.88, abs=0.01)
    assert rec.to_dict()["recommended"]["files"] == ["m-Q8_0.gguf"]


def test_decent_quant_fully_on_gpu_beats_better_quant_split_across_gpu_and_cpu():
    quants = [QuantOption("Q4_K_M", int(4.6 * GIB), ("q4.gguf",)), QuantOption("IQ3_M", int(2.2 * GIB), ("iq3.gguf",))]

    rec = recommend_model_fit("m", 4096, hardware=_gpu(), info=_llama3b_info(quants))

    assert rec.recommended_quant == "IQ3_M"
    assert rec.best_target == QuantFitStatus.GPU_FULL


def test_partial_offload_prefers_q4_over_heavily_compressed_gpu_only_quant():
    quants = [
        QuantOption("Q8_0", int(8.0 * GIB), ("q8.gguf",)),
        QuantOption("Q4_K_M", int(4.6 * GIB), ("q4.gguf",)),
        QuantOption("Q2_K", int(1.5 * GIB), ("q2.gguf",)),
    ]
    rec = recommend_model_fit("m", 4096, hardware=_gpu(), info=_llama3b_info(quants))

    assert rec.recommended_quant == "Q4_K_M"
    assert rec.best_target == QuantFitStatus.PARTIAL
    assert "n_gpu_layers=" in rec.summary_message
    assert any("Q2_K" in s and "entirely on the GPU" in s for s in rec.suggestions)


def test_kv_cache_hint_trained_context_note_and_kv_type():
    quants = [QuantOption("Q4_K_M", int(1.9 * GIB), ("q4.gguf",))]
    info = _llama3b_info(quants)
    info.architecture = replace(info.architecture, context_length=8192)

    rec = recommend_model_fit("m", 32768, hardware=_gpu(vram=24, free=23), info=info)
    q8 = recommend_model_fit("m", 32768, hardware=_gpu(vram=24, free=23), info=info, kv_cache_type="q8_0")

    assert any("--kv-cache q8_0" in s for s in rec.suggestions)
    assert any("exceeds the model's trained context" in n for n in rec.notes)
    assert q8.results[0].kv_cache_memory_gb < rec.results[0].kv_cache_memory_gb / 1.8
    with pytest.raises(ValueError, match="Unknown KV cache type"):
        recommend_model_fit("m", 4096, hardware=_gpu(), info=info, kv_cache_type="q3")


def test_installed_ollama_quant_anchors_the_estimated_ladder():
    installed = QuantOption("Q4_K_M", 2_019_393_189, installed=True)
    rec = recommend_model_fit("llama3.2:3b", 4096, hardware=_gpu(), info=_llama3b_info([installed], source="ollama"))

    labels = [r.quant for r in rec.results]
    assert labels.count("Q4_K_M") == 1 and "Q8_0" in labels and "FP16" in labels
    row = next(r for r in rec.results if r.quant == "Q4_K_M")
    assert row.installed and row.size_exact and row.weights_memory_gb == pytest.approx(1.88, abs=0.01)
    assert not next(r for r in rec.results if r.quant == "Q8_0").size_exact
    assert "*" in rec.format_table()


def test_moe_note_when_offloading():
    info = _llama3b_info([QuantOption("Q4_K_M", int(16 * GIB), ("q4.gguf",))])
    info.architecture = replace(info.architecture, expert_count=128, expert_used_count=8, active_param_count=int(3.3e9))

    rec = recommend_model_fit("moe", 4096, hardware=_gpu(ram=32, available=28), info=info)

    assert rec.best_target == QuantFitStatus.PARTIAL
    assert any("MoE model" in n and "--n-cpu-moe" in n for n in rec.notes)
    assert rec.results[0].speed_description == "Good (MoE)"


# ---------------------------------------------------------------- manual memory (--vram / --ram / --unified)

from omnillm.core.hardware import override_hardware  # noqa: E402

_CPU_BOX = HardwareProfile("Linux", "6.8", "x86_64", 8, 32.0, 30.0)  # e.g. an AMD GPU that nvidia-smi can't see


def test_override_hardware_without_flags_returns_the_detected_profile():
    assert override_hardware(_CPU_BOX) is _CPU_BOX


def test_override_vram_plans_for_a_dedicated_gpu_with_all_but_half_a_gb_free():
    hw = override_hardware(_CPU_BOX, vram_gb=24)

    assert (hw.has_cuda, hw.gpu_count, hw.total_vram_gb, hw.free_vram_gb) == (True, 1, 24.0, 23.5)
    assert hw.manual == ("--vram 24 GB",) and _CPU_BOX.manual == () and not _CPU_BOX.has_cuda  # a copy
    assert plan_placement(13.0, 1.0, 0.5, 32, hw).status == QuantFitStatus.GPU_FULL
    assert plan_placement(13.0, 1.0, 0.5, 32, _CPU_BOX).status == QuantFitStatus.CPU_RAM


def test_override_vram_zero_means_cpu_only_and_replaces_a_detected_gpu():
    hw = override_hardware(_gpu(vram=8.0, free=7.0), vram_gb=0)

    assert (hw.has_cuda, hw.gpu_count, hw.gpu_name, hw.total_vram_gb) == (False, 0, None, 0.0)
    assert plan_placement(2.0, 0.5, 0.5, 28, hw).status == QuantFitStatus.CPU_RAM


def test_override_ram_counts_85_percent_as_available_and_keeps_the_detected_gpu():
    hw = override_hardware(_gpu(vram=4.0, free=3.6), ram_gb=64)

    assert (hw.total_ram_gb, hw.available_ram_gb) == (64.0, 54.4)
    assert (hw.has_cuda, hw.free_vram_gb) == (True, 3.6)
    assert hw.manual == ("--ram 64 GB",)


def test_override_unified_plans_for_a_mac_with_that_much_ram():
    hw = override_hardware(_CPU_BOX, ram_gb=64, unified=True)

    assert hw.is_apple_silicon and not hw.has_cuda
    assert hw.total_vram_gb == pytest.approx(64 * 0.75)
    assert plan_placement(40.0, 2.0, 1.0, 80, hw).status == QuantFitStatus.METAL_UNIFIED
    assert plan_placement(50.0, 2.0, 1.0, 80, hw).status == QuantFitStatus.CPU_RAM  # over 48 GB, under 54.4
    assert plan_placement(60.0, 2.0, 1.0, 80, hw).status == QuantFitStatus.OOM
    assert hw.manual == ("--ram 64 GB", "--unified")


def test_override_ram_on_a_mac_resizes_its_unified_memory():
    mac = HardwareProfile("Darwin", "23", "arm64", 12, 16.0, 10.0, is_apple_silicon=True, total_vram_gb=12.0)
    hw = override_hardware(mac, ram_gb=128)

    assert hw.is_apple_silicon and hw.total_vram_gb == 96.0


def test_override_vram_on_a_mac_plans_for_a_dedicated_gpu_instead():
    mac = HardwareProfile("Darwin", "23", "arm64", 12, 16.0, 10.0, is_apple_silicon=True, total_vram_gb=12.0)
    hw = override_hardware(mac, vram_gb=24)

    assert hw.has_cuda and not hw.is_apple_silicon


def test_override_hardware_rejects_unified_with_vram_and_bad_sizes():
    with pytest.raises(ValueError, match="give --ram instead of --vram"):
        override_hardware(_CPU_BOX, vram_gb=24, unified=True)
    with pytest.raises(ValueError, match="positive"):
        override_hardware(_CPU_BOX, ram_gb=0)
    with pytest.raises(ValueError, match="positive"):
        override_hardware(_CPU_BOX, vram_gb=-1)


def test_profile_lines_mark_manual_memory_and_hint_at_vram_when_no_gpu_is_found():
    detected = "\n".join(_CPU_BOX.profile_lines())
    assert "Detected Hardware Profile" in detected and "pass --vram GB" in detected

    manual = "\n".join(override_hardware(_CPU_BOX, vram_gb=24, ram_gb=64).profile_lines())
    assert "memory set manually" in manual and "Set by hand:  --ram 64 GB, --vram 24 GB" in manual
    assert "Dedicated GPU (24.00 GB VRAM, 23.50 GB Free)" in manual
    assert "pass --vram" not in manual


def test_format_table_is_ascii_only_and_keeps_columns_aligned():
    quants = [
        QuantOption("Q8_0", int(40.0 * GIB), ("q8.gguf",)),  # OOM
        QuantOption("Q6_K", int(10.0 * GIB), ("q6.gguf",)),  # CPU_RAM
        QuantOption("Q4_K_M", int(4.6 * GIB), ("q4.gguf",)),  # PARTIAL
        QuantOption("Q2_K", int(1.5 * GIB), ("q2.gguf",)),  # GPU_FULL
    ]
    info = _llama3b_info(quants)
    info.architecture = replace(info.architecture, context_length=2048)
    rec = recommend_model_fit(
        "org/Llama-3.2-3B-GGUF",
        4096,
        hardware=_gpu(vram=4.0, free=3.6, ram=16.0, available=12.0),
        info=info,
    )

    text = rec.format_table()
    assert text.isascii()
    for tag in ("[GPU]", "[SPLIT]", "[NO]"):
        assert tag in text
    assert ">  Q4_K_M" in text

    lines = text.splitlines()
    header = next(line for line in lines if "QUANT" in line and "QUALITY" in line)
    quality_col = header.index("QUALITY")
    speed_col = header.index("SPEED")
    fit_col = header.index("FIT")

    data_rows = [line for line in lines if any(t in line for t in ("[GPU]", "[SPLIT]", "[CPU]", "[NO]"))]
    assert len(data_rows) == len(quants)
    for row in data_rows:
        # Every row's FIT tag, QUALITY text, and SPEED text start at the exact header column.
        assert row[fit_col] == "["
        assert row[quality_col] != " " and row[quality_col - 1] == " "
        assert row[speed_col] != " " and row[speed_col - 1] == " "


def test_fit_cli_output_is_ascii_and_aligned(monkeypatch, capsys):
    from omnillm.__main__ import _handle_fit, build_parser

    parser = build_parser()
    fake_hw = _gpu(vram=8.0, free=7.5, ram=32.0, available=28.0)
    monkeypatch.setattr("omnillm.core.hardware.detect_hardware", lambda: fake_hw)

    # The compatibility matrix is pure ASCII and keeps QUANT/EST. MEMORY aligned.
    args = parser.parse_args(["fit"])
    _handle_fit(args)
    matrix_out = capsys.readouterr().out
    assert matrix_out.isascii()
    matrix_lines = matrix_out.splitlines()
    matrix_header = next(line for line in matrix_lines if line.startswith("MODEL"))
    quant_col = matrix_header.index("QUANT")
    mem_col = matrix_header.index("EST. MEMORY")
    matrix_rows = [line for line in matrix_lines if any(t in line for t in ("[GPU]", "[SPLIT]", "[CPU]", "[NO]"))]
    assert matrix_rows
    for row in matrix_rows:
        assert row[quant_col] != " " and row[quant_col - 1] == " "
        assert row[mem_col] != " " and row[mem_col - 1] == " "

    # So is the single-model table.
    args_env = parser.parse_args(["fit", "llama-3.1-8b", "--offline"])
    _handle_fit(args_env)
    single_out = capsys.readouterr().out
    assert single_out.isascii()
    assert "Model Fit Analysis: llama-3.1-8b" in single_out
