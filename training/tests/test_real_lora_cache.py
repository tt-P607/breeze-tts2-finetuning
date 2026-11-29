from pathlib import Path

import torch

from training.real_lora import FrozenTextFeatureCache, move_example


class _FrozenTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)


class _DummyModel(torch.nn.Module):
    text_encoder_trainable = False

    def __init__(self):
        super().__init__()
        self.text_encoder = _FrozenTextEncoder()
        self.calls = 0

    def encode_text_features(self, *, input_ids, text_ids_mask, text_ids_len):
        self.calls += 1
        assert input_ids.device.type == "cpu"
        return (
            (int(text_ids_len[0]),),
            (input_ids[:, : int(text_ids_len[0])].to(torch.bfloat16),),
            None,
        )


def _write_example(path: Path) -> None:
    torch.save(
        {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "text_ids_mask": torch.ones(1, 3, dtype=torch.bool),
            "text_ids_len": torch.tensor([3], dtype=torch.long),
            "input_values": torch.ones(1, 1, 2, dtype=torch.long),
            "labels": torch.zeros(1, 3, dtype=torch.long),
        },
        path,
    )


def test_frozen_text_features_are_cpu_lru_reused(tmp_path: Path):
    path = tmp_path / "example.pt"
    _write_example(path)
    model = _DummyModel().eval()
    cache = FrozenTextFeatureCache(max_entries=1)

    first = move_example(
        path, "cpu", text_feature_cache=cache, model=model
    )
    second = move_example(
        path, "cpu", text_feature_cache=cache, model=model
    )

    assert model.calls == 1
    assert cache.misses == 1
    assert cache.hits == 1
    assert first["text_encoder_features"][1][0].device.type == "cpu"
    assert second["text_encoder_features"][1][0].dtype == torch.bfloat16


def test_trainable_text_encoder_falls_back_without_cache(tmp_path: Path):
    path = tmp_path / "example.pt"
    _write_example(path)
    model = _DummyModel().eval()
    model.text_encoder_trainable = True
    cache = FrozenTextFeatureCache(max_entries=1)

    moved = move_example(
        path, "cpu", text_feature_cache=cache, model=model
    )

    assert "text_encoder_features" not in moved
    assert model.calls == 0


def test_legacy_example_without_text_keys_keeps_original_move_path(tmp_path: Path):
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
            "input_values": torch.ones(1, 1, 2, dtype=torch.long),
            "labels": torch.zeros(1, 2, dtype=torch.long),
        },
        path,
    )

    moved = move_example(
        path,
        "cpu",
        text_feature_cache=FrozenTextFeatureCache(),
        model=_DummyModel().eval(),
    )

    assert set(moved) == {"input_ids", "input_values", "labels"}
