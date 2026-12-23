"""Popular local models: the `fit` compatibility matrix and the models `pick --suggest` can download.

Names are Ollama library tags. Sizes are what the default tag downloads (approximate, in GB = 10^9 bytes; where
ollama.com shows a range, the upper end, so disk budgets and fit stay on the safe side);
after a download, `pick` re-checks the model against its real metadata. Updating the list is a one-line
change here.
"""

from dataclasses import dataclass

from omnillm.core.model_info import ModelInfo, QuantOption, estimated_architecture


@dataclass(frozen=True, slots=True)
class CatalogModel:
    name: str
    params_b: float
    description: str
    download_gb: float
    active_b: float | None = None  # active parameters per token, for MoE models
    quant: str = "Q4_K_M"  # what the default tag ships
    suggest: bool = True  # offered by `pick --suggest` (tiny test models aren't)


MODEL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel("smollm:135m", 0.135, "Ultra-fast lightweight model for embedded & testing", 0.09, suggest=False),
    CatalogModel("llama3.2:1b", 1.0, "High-efficiency edge & mobile model", 1.3, quant="Q8_0"),
    CatalogModel("llama3.2:3b", 3.2, "Strong quality-to-size ratio for laptops", 2.0),
    CatalogModel("qwen3.5:4b", 4.21, "Small multimodal model with thinking and tool calling", 4.0),
    CatalogModel("qwen3.5:9b", 8.95, "General-purpose multimodal workhorse with thinking mode", 7.6),
    CatalogModel("gemma4:12b", 11.9, "Multimodal (vision) mid-size model", 8.0),
    CatalogModel("gpt-oss:20b", 20.9, "MoE: ~3.6B active, fast even with partial offload", 14.0, 3.6, "MXFP4"),
    CatalogModel("gemma4:26b", 25.2, "MoE: ~3.8B active, multimodal, fast even with partial offload", 19.0, 3.8),
    CatalogModel("qwen3.8:27b", 27.3, "Dense model for coding and agentic tasks", 19.0),
    CatalogModel("qwen3.6:35b", 35.5, "MoE: ~3B active, agentic coding with thinking mode", 23.0, 3.0),
    CatalogModel("llama3.3:70b", 70.6, "Large dense model for multi-GPU / high-memory Macs", 43.0),
    CatalogModel("qwen3.5:122b", 122.0, "MoE: ~10B active, for 128 GB Macs and multi-GPU rigs", 81.0, 10.0),
)


def catalog_model_info(model: CatalogModel) -> ModelInfo:
    """Estimated metadata, anchored on the file the default tag downloads.

    The download is recorded as the "installed" quant, which is how `fit` sizes an installed Ollama model, so
    the analysis describes the file `ollama pull` would fetch rather than a quant of `fit`'s choosing.
    """
    return ModelInfo(
        name=model.name,
        architecture=estimated_architecture(model.params_b, model.active_b),
        source="estimated",
        quants=[QuantOption(model.quant, int(model.download_gb * 1e9), installed=True)],
    )
