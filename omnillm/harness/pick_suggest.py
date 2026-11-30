"""`pick --suggest`: catalog models that fit this machine and aren't installed, downloaded within a disk budget.

The flow (the CLI adds a preview and a confirmation in between):

1. `suggest_candidates`: every catalog model that `fit` says runs here, at a useful speed, and isn't installed.
2. `select_downloads`: the largest suggestions that fit in the disk budget.
3. `download_candidates`: pulls them into Ollama, then re-checks each against its real metadata.
4. `PickHarness.run` measures them alongside the installed models.
5. `remove_downloads`: removes what this run downloaded and didn't win. Models you already had are never touched.
"""

import os
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from omnillm.core.catalog import MODEL_CATALOG, CatalogModel, catalog_model_info
from omnillm.core.errors import InvalidRequestError, OmniLLMError
from omnillm.core.fit import analyze_model_fit
from omnillm.core.hardware import HardwareProfile, QuantFitResult, QuantFitStatus, recommend_model_fit
from omnillm.core.manager import LocalLLMManager
from omnillm.core.model_info import GIB, ModelArchitecture
from omnillm.harness.pick import (
    DEFAULT_CONTEXT,
    Analyze,
    PickCandidate,
    _duration,
    _failure_reason,
    _ollama_key,
    _quant_in_use,
    is_local_host,
)

#: On a machine without a GPU, larger models (by active parameters) are too slow to be worth a download.
CPU_MAX_ACTIVE_B = 8.5
#: On a machine with a GPU, a dense model with less than this share of its layers on the GPU runs at close to
#: CPU speed (MoE models don't: only a few experts run per token).
MIN_DENSE_GPU_SHARE = 0.5
#: Disk space to leave free after all downloads.
MIN_FREE_DISK_GB = 2.0


def ollama_backend(manager: LocalLLMManager) -> str | None:
    """The Ollama backend downloads go to: the default backend if it is Ollama, else the first Ollama backend."""
    from omnillm.adapters.ollama_adapter import OllamaAdapter

    names = [manager.default_backend, *(n for n in manager.backend_names if n != manager.default_backend)]
    for name in names:
        try:
            if isinstance(manager._get_backend(name), OllamaAdapter):
                return name
        except (OmniLLMError, ImportError):
            continue
    return None


def suggest_candidates(
    manager: LocalLLMManager,
    hardware: HardwareProfile,
    existing: Sequence[PickCandidate] = (),
    *,
    context_length: int = DEFAULT_CONTEXT,
    kv_cache_type: str = "f16",
    backend: str | None = None,
    catalog: Sequence[CatalogModel] | None = None,
) -> list[PickCandidate]:
    """Catalog models that would run here at a useful speed and aren't installed (or already candidates).

    Excluded: models that don't fit; on a machine with a GPU, models that would run from system RAM only and
    dense models with less than `MIN_DENSE_GPU_SHARE` of their layers on the GPU; on machines without one,
    models above `CPU_MAX_ACTIVE_B` active parameters. Largest first.
    """
    backend = backend or ollama_backend(manager)
    if backend is None:
        raise InvalidRequestError("--suggest needs an Ollama backend: suggested models are Ollama library tags.")
    installed = {_ollama_key(model) for model in manager._get_backend(backend).list_models()}
    taken = {(c.target.backend, _ollama_key(c.target.model)) for c in existing}
    accelerated = hardware.has_cuda or hardware.is_apple_silicon

    suggestions: list[PickCandidate] = []
    for model in MODEL_CATALOG if catalog is None else catalog:
        key = _ollama_key(model.name)
        if not model.suggest or key in installed or (backend, key) in taken:
            continue
        if not accelerated and (model.active_b or model.params_b) > CPU_MAX_ACTIVE_B:
            continue
        fit = recommend_model_fit(
            model.name, context_length, hardware=hardware, info=catalog_model_info(model), kv_cache_type=kv_cache_type
        )
        quant = next(r for r in fit.results if r.installed)  # the file the default tag downloads
        quant.installed, quant.size_exact = False, False
        if not quant.fits or (accelerated and _mostly_on_cpu(quant, fit.architecture)):
            continue
        ref = f"{backend}/{model.name}"
        suggestions.append(
            PickCandidate(
                ref=ref,
                target=manager.resolve(ref),
                fit=fit,
                quant=quant,
                installed=False,
                download_gb=model.download_gb,
            )
        )
    suggestions.sort(key=lambda c: c.fit.param_count_b if c.fit else 0.0, reverse=True)
    return suggestions


def _mostly_on_cpu(quant: QuantFitResult, architecture: ModelArchitecture | None) -> bool:
    """Runs at close to CPU speed: from system RAM only, or dense with too few layers on the GPU."""
    if quant.status == QuantFitStatus.CPU_RAM:
        return True
    if quant.status != QuantFitStatus.PARTIAL or architecture is None or architecture.is_moe:
        return False
    return (quant.n_gpu_layers or 0) / max(architecture.n_layers, 1) < MIN_DENSE_GPU_SHARE


def select_downloads(candidates: Sequence[PickCandidate], budget_gb: float) -> float:
    """Keeps the suggestions that fit in `budget_gb`, largest first; marks the rest skipped. Returns the total."""
    total = 0.0
    for candidate in candidates:
        if candidate.status != "pending" or candidate.installed:
            continue
        size = candidate.download_gb or 0.0
        if total + size > budget_gb:
            candidate.status = "skipped"
            candidate.reason = f"~{size:.1f} GB download doesn't fit in the rest of --disk-budget"
            continue
        total += size
    return total


def pending_downloads(candidates: Sequence[PickCandidate]) -> list[PickCandidate]:
    return [c for c in candidates if c.status == "pending" and not c.installed]


def ollama_models_dir() -> Path | None:
    """Where a local Ollama server keeps models: $OLLAMA_MODELS, else the usual user and service locations."""
    configured = os.environ.get("OLLAMA_MODELS")
    options = [Path(configured)] if configured else []
    options += [Path.home() / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")]
    return next((path for path in options if path.is_dir()), None)


def free_disk_gb(manager: LocalLLMManager, backend: str) -> float | None:
    """Free space where the Ollama server stores models, if it runs on this machine and the folder is found."""
    adapter: Any = manager._get_backend(backend)
    if not is_local_host(str(getattr(adapter, "host", ""))):
        return None
    folder = ollama_models_dir()
    return shutil.disk_usage(folder).free / 1e9 if folder else None


class _DownloadProgress:
    """Prints a download's progress every 10%, with speed and time left.

    Ollama reveals a model's layers one after another, so the reported total grows during the pull. Progress
    is measured against the expected size (or the reported total, if larger) and never shows 100% before the
    pull has finished: `finish` prints the final line.
    """

    def __init__(self, say: Callable[[str], None], expected_bytes: int):
        self._say = say
        self._expected = expected_bytes
        self._start = time.perf_counter()
        self._shown = -1
        self._done = 0

    def __call__(self, done: int, total: int) -> None:
        self._done = done
        size = max(total, self._expected, 1)
        step = min(done * 10 // size, 9) * 10
        if step <= self._shown:
            return
        self._shown = step
        rate = done / max(time.perf_counter() - self._start, 1e-9)
        line = f"      {step:3d}%  {done / 1e9:.1f}/~{size / 1e9:.1f} GB"
        if done > 0:
            line += f"  {rate / 1e6:.0f} MB/s, about {_duration(max(size - done, 0) / rate)} left"
        self._say(line)

    def finish(self) -> None:
        self._say(f"      done: {self._done / 1e9:.1f} GB in {_duration(time.perf_counter() - self._start)}")


def download_candidates(
    manager: LocalLLMManager,
    candidates: Sequence[PickCandidate],
    *,
    budget_gb: float,
    hardware: HardwareProfile,
    context_length: int = DEFAULT_CONTEXT,
    kv_cache_type: str = "f16",
    analyze: Analyze | None = None,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Pulls each pending suggestion, staying within `budget_gb` as real sizes become known.

    After each download the model is analysed again from its real metadata; one that turns out not to fit is
    marked skipped (and, like every download that doesn't win, removed later by `remove_downloads`).
    """
    say = progress or (lambda _message: None)
    queue = pending_downloads(candidates)
    used = 0.0
    for index, candidate in enumerate(queue, start=1):
        size = candidate.download_gb or 0.0
        if used + size > budget_gb:
            candidate.status = "skipped"
            candidate.reason = f"~{size:.1f} GB download doesn't fit in the rest of --disk-budget"
            continue
        say(f"⬇️  [{index}/{len(queue)}] {candidate.target.model} (~{size:.1f} GB)")
        adapter: Any = manager._get_backend(candidate.target.backend)
        progress_line = _DownloadProgress(say, int(size * 1e9))
        try:
            adapter.download_model(candidate.target.model, progress=progress_line)
        except Exception as error:  # report it and move on to the next download
            candidate.status, candidate.reason = "failed", f"download failed: {_failure_reason(error)}"
            continue
        progress_line.finish()
        candidate.downloaded = candidate.installed = True
        used += _recheck(manager, candidate, hardware, context_length, kv_cache_type, analyze) or size


def _recheck(
    manager: LocalLLMManager,
    candidate: PickCandidate,
    hardware: HardwareProfile,
    context_length: int,
    kv_cache_type: str,
    analyze: Analyze | None,
) -> float | None:
    """Re-runs fit on a downloaded model's real metadata; returns its real size in GB when known."""
    try:
        fit = (analyze or analyze_model_fit)(
            candidate.ref,
            context_length=context_length,
            manager=manager,
            hardware=hardware,
            kv_cache_type=kv_cache_type,
        )
    except (OmniLLMError, ValueError):
        return None  # keep the catalog-based analysis
    quant = _quant_in_use(fit, candidate.target)
    candidate.fit, candidate.quant = fit, quant
    if quant is None or not quant.fits:
        needs = f": needs ~{quant.required_memory_gb:.1f} GB" if quant else ""
        candidate.status, candidate.reason = "skipped", f"downloaded, but doesn't fit after all{needs}"
    if quant is not None and quant.installed and quant.size_exact:
        return quant.weights_memory_gb * GIB / 1e9
    return None


def remove_downloads(
    manager: LocalLLMManager, candidates: Sequence[PickCandidate], keep: PickCandidate | None
) -> tuple[list[PickCandidate], list[tuple[PickCandidate, str]]]:
    """Removes every model this run downloaded except `keep`. Returns (removed, [(candidate, error)])."""
    removed: list[PickCandidate] = []
    errors: list[tuple[PickCandidate, str]] = []
    for candidate in candidates:
        if not candidate.downloaded or candidate.removed or candidate is keep:
            continue
        adapter: Any = manager._get_backend(candidate.target.backend)
        try:
            adapter.delete_model(candidate.target.model)
        except Exception as error:  # report it; the rest can still be removed
            errors.append((candidate, _failure_reason(error)))
            continue
        candidate.removed = True
        removed.append(candidate)
    return removed, errors


def parse_size_gb(text: str) -> float:
    """'20GB', '20G', '500MB', '1.5TB' or a plain number of GB → GB."""
    value = text.strip().upper().removesuffix("B")
    scale = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}
    unit = value[-1:] if value[-1:] in scale else "G"
    number = value[:-1] if value[-1:] in scale else value
    try:
        size = float(number) * scale[unit]
    except ValueError:
        raise ValueError(f"expected a size like 20GB or 500MB, got {text!r}") from None
    if size <= 0:
        raise ValueError(f"expected a positive size, got {text!r}")
    return size
