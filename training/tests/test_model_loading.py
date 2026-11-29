from types import SimpleNamespace

import torch

from training.model_loading import (
    configure_eager_attention,
    move_training_model_modules,
)


def test_configure_eager_attention_handles_mixed_nested_config_shapes():
    backbone = {"model_type": "qwen3"}
    depth_decoder = SimpleNamespace(use_cache=True)
    text_encoder = SimpleNamespace(preferred_attn_implementation="flash_attention_2")
    config = SimpleNamespace(
        use_cache=True,
        backbone_config=backbone,
        depth_decoder_config=depth_decoder,
        text_encoder_config=text_encoder,
    )

    configure_eager_attention(config)

    assert config._attn_implementation == "eager"
    assert config.use_cache is False
    assert backbone["_attn_implementation"] == "eager"
    assert backbone["preferred_attn_implementation"] == "eager"
    assert backbone["use_cache"] is False
    assert depth_decoder._attn_implementation == "eager"
    assert depth_decoder.use_cache is False
    assert text_encoder._attn_implementation == "eager"
    assert text_encoder.preferred_attn_implementation == "eager"


def test_cached_training_module_move_keeps_tied_active_weights_together():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            shared = torch.nn.Parameter(torch.ones(2, 2))
            self.active = torch.nn.Linear(2, 2, bias=False)
            self.active.weight = shared
            self.active_alias = torch.nn.Linear(2, 2, bias=False)
            self.active_alias.weight = shared
            self.codec_model = torch.nn.Linear(2, 2, bias=False)
            self.embed_text_tokens = torch.nn.Embedding(4, 2)
            self.text_encoder = torch.nn.Identity()

    model = move_training_model_modules(ToyModel(), device="meta")

    assert model.active.weight.device.type == "meta"
    assert model.active_alias.weight.device.type == "meta"
    assert model.active.weight is model.active_alias.weight
    assert model.codec_model.weight.device.type == "cpu"
    assert model.embed_text_tokens.weight.device.type == "cpu"


def test_cached_training_move_keeps_fallback_embedding_on_device_without_text_encoder():
    class FallbackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.codec_model = torch.nn.Linear(2, 2, bias=False)
            self.embed_text_tokens = torch.nn.Embedding(4, 2)
            self.text_encoder = None

    model = move_training_model_modules(FallbackModel(), device="meta")

    assert model.codec_model.weight.device.type == "cpu"
    assert model.embed_text_tokens.weight.device.type == "meta"
