from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

from models.breeze import BreezeForConditionalGeneration
from models.breeze_config import BreezeConfig

# The codec is bypassed because the training cache already contains discrete
# audio codebooks.  ``embed_text_tokens`` is bypassed only for models that have
# a text encoder; models without one still use that fallback on the accelerator.
# Keep this policy opt-in so raw-audio, evaluation, preparation, and full-SFT
# callers retain the historical placement.
TRAINING_CPU_MODULES = frozenset(("codec_model",))


def configure_eager_attention(config):
    """Propagate eager attention through object and dictionary sub-configs."""

    config._attn_implementation = "eager"
    config.use_cache = False
    for nested_name in (
        "backbone_config",
        "depth_decoder_config",
        "text_encoder_config",
    ):
        nested = getattr(config, nested_name, None)
        if nested is None:
            continue
        if isinstance(nested, dict):
            nested["_attn_implementation"] = "eager"
            nested["preferred_attn_implementation"] = "eager"
            nested["use_cache"] = False
            continue
        nested._attn_implementation = "eager"
        if hasattr(nested, "preferred_attn_implementation"):
            nested.preferred_attn_implementation = "eager"
        if hasattr(nested, "use_cache"):
            nested.use_cache = False
    return config


def load_eager_config(model_root: str | Path) -> BreezeConfig:
    """Load Breeze while propagating eager attention through every nested model."""

    config = BreezeConfig.from_pretrained(model_root)
    configure_eager_attention(config)
    return config


def load_training_model(
    model_root: str | Path,
    *,
    device: str,
    offload_unused_training_modules: bool = False,
) -> BreezeForConditionalGeneration:
    config = load_eager_config(model_root)
    model = BreezeForConditionalGeneration.from_pretrained(
        model_root,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    if offload_unused_training_modules:
        move_training_model_modules(model, device=device)
    else:
        model.to(device)
    model.config.use_cache = False
    return model


def move_training_model_modules(
    model: BreezeForConditionalGeneration,
    *,
    device: str,
) -> BreezeForConditionalGeneration:
    """Place only cached-training modules on the accelerator.

    ``real_lora`` feeds model-ready examples containing ``input_values`` and
    ``text_ids_mask``/``text_ids_len``.  In that contract the codec and the
    fallback ``embed_text_tokens`` path are not executed.  Moving each unique
    parameter and buffer exactly once avoids the transient all-GPU placement
    caused by ``model.to(device)`` and keeps Breeze's tied codebook weights
    tied while preserving the historical default for every other caller.
    """

    cpu_modules = set(TRAINING_CPU_MODULES)
    if getattr(model, "text_encoder", None) is not None:
        cpu_modules.add("embed_text_tokens")

    def target_for_name(name: str) -> str:
        root_name = name.split(".", 1)[0]
        return "cpu" if root_name in cpu_modules else device

    def resolve_parent(name: str):
        parts = name.split(".")
        module = model
        for part in parts[:-1]:
            module = module._modules[part]
        return module, parts[-1]

    parameters: dict[int, tuple[torch.nn.Parameter, list[str]]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        record = parameters.setdefault(id(parameter), (parameter, []))
        record[1].append(name)
    for parameter, names in parameters.values():
        targets = {target_for_name(name) for name in names}
        if len(targets) != 1:
            raise RuntimeError(
                "a tied parameter crosses cached-training CPU/GPU placement: "
                f"{names}"
            )
        target = targets.pop()
        moved = torch.nn.Parameter(
            parameter.detach().to(target), requires_grad=parameter.requires_grad
        )
        if parameter.grad is not None:
            moved.grad = parameter.grad.detach().to(target)
        for name in names:
            parent, key = resolve_parent(name)
            parent._parameters[key] = moved

    buffers: dict[int, tuple[torch.Tensor, list[str]]] = {}
    for name, buffer in model.named_buffers(remove_duplicate=False):
        record = buffers.setdefault(id(buffer), (buffer, []))
        record[1].append(name)
    for buffer, names in buffers.values():
        targets = {target_for_name(name) for name in names}
        if len(targets) != 1:
            raise RuntimeError(
                "a tied buffer crosses cached-training CPU/GPU placement: "
                f"{names}"
            )
        moved = buffer.to(targets.pop())
        for name in names:
            parent, key = resolve_parent(name)
            parent._buffers[key] = moved
    return model


def load_tokenizer(model_root: str | Path):
    # Transformers 4.57.3 treats any local 4.57.3 model config as a possible
    # Mistral tokenizer. Breeze uses GemmaTokenizerFast with one whitespace
    # Split pre-tokenizer, so the Mistral sequence-index patch is inapplicable.
    return AutoTokenizer.from_pretrained(model_root, fix_mistral_regex=False)
