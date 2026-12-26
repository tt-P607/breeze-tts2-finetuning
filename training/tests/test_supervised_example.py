from types import SimpleNamespace

import pytest
import torch

from models.breeze import BreezeForConditionalGeneration
from training.real_data import (
    ManifestRow,
    read_manifest,
    select_rows,
    template_name_for_row,
)
from training.real_lora import example_index, lr_multiplier
from training.supervised_example import (
    IGNORE_INDEX,
    build_supervised_example,
    example_summary,
    make_supervised_labels,
    normalize_audio_tokens,
)

CONFIG = SimpleNamespace(
    audio_token_id=20,
    audio_eos_token_id=21,
    num_codebooks=4,
    codebook_eos_token_id=99,
    hidden_size=8,
)


def test_labels_supervise_audio_placeholders_only() -> None:
    input_ids = torch.tensor([[3, 4, 20, 20, 21]])
    labels = make_supervised_labels(input_ids, CONFIG)
    assert labels.tolist() == [[IGNORE_INDEX, IGNORE_INDEX, 20, 20, IGNORE_INDEX]]


def test_labels_require_audio_placeholders() -> None:
    with pytest.raises(ValueError, match="no audio placeholder"):
        make_supervised_labels(torch.tensor([[3, 4, 21]]), CONFIG)


def test_labels_require_one_eos_per_example() -> None:
    with pytest.raises(ValueError, match="exactly one audio EOS"):
        make_supervised_labels(torch.tensor([[3, 20, 21, 21]]), CONFIG)


def test_labels_require_rank_two_input() -> None:
    with pytest.raises(ValueError, match="rank 2"):
        make_supervised_labels(torch.tensor([3, 20, 21]), CONFIG)


def test_audio_token_ids_are_normalized_to_long() -> None:
    tokens = torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int16)
    normalized = normalize_audio_tokens(tokens)
    assert normalized.dtype == torch.long
    assert normalized.tolist() == tokens.tolist()


def test_audio_token_ids_reject_floating_point_values() -> None:
    with pytest.raises(TypeError, match="integer IDs"):
        normalize_audio_tokens(torch.zeros((1, 2, 3), dtype=torch.float32))


def test_manifest_selection_is_seeded_and_stable(tmp_path) -> None:
    rows = [
        ManifestRow(index, tmp_path / f"{index}.wav", f"row {index}")
        for index in range(1, 8)
    ]
    first = select_rows(rows, limit=4, seed=42)
    second = select_rows(list(reversed(rows)), limit=4, seed=42)
    assert first == second
    assert select_rows(rows, limit=4, seed=43) != first


def test_example_schedule_is_resume_derivable() -> None:
    uninterrupted = [example_index(step, 7, seed=42) for step in range(20)]
    resumed = [example_index(step, 7, seed=42) for step in range(9)] + [
        example_index(step, 7, seed=42) for step in range(9, 20)
    ]
    assert uninterrupted == resumed
    assert sorted(uninterrupted[:7]) == list(range(7))


def test_learning_rate_multiplier_warms_then_decays() -> None:
    values = [lr_multiplier(step, warmup_steps=2, max_steps=10) for step in range(10)]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(1.0)
    assert values[-1] < values[2]


def test_labels_mask_reference_audio_and_supervise_target_only() -> None:
    # [ref_text(3,4), ref_audio(20,20), ref_eos(21), target_text(5,6), target_audio(20,20,20), target_eos(21)]
    input_ids = torch.tensor([[3, 4, 20, 20, 21, 5, 6, 20, 20, 20, 21]])
    labels = make_supervised_labels(
        input_ids, CONFIG, prompt_audio_frames=2, prompt_audio_eos=1
    )
    assert labels.tolist() == [
        [
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            IGNORE_INDEX,
            20,
            20,
            20,
            21,
        ]
    ]


def test_merge_preserves_masked_reference_audio_and_eos_in_3d_labels() -> None:
    class _FakeBackbone(torch.nn.Module):
        def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
            return torch.ones(
                (*tokens.shape[:-1], CONFIG.hidden_size), dtype=torch.float32
            )

    class _FakeModel:
        config = CONFIG
        text_encoder = None
        backbone_eos_token_id = 777
        embed_text_tokens = torch.nn.Embedding(32, CONFIG.hidden_size)
        backbone_model = _FakeBackbone()

    fake = _FakeModel()
    # Multi-segment with reference audio (2 frames + eos) and target audio (3 frames + eos)
    input_ids = torch.tensor([[3, 20, 20, 21, 5, 20, 20, 20, 21]], dtype=torch.long)
    input_values = torch.tensor(
        [
            [
                [10, 11, 12, 13],
                [14, 15, 16, 17],
                [30, 31, 32, 33],
                [34, 35, 36, 37],
                [38, 39, 40, 41],
            ]
        ],
        dtype=torch.long,
    )
    labels = make_supervised_labels(
        input_ids, CONFIG, prompt_audio_frames=2, prompt_audio_eos=1
    )
    merged = BreezeForConditionalGeneration._merge_input_ids_with_input_values(
        fake, input_ids=input_ids, input_values=input_values, labels=labels
    )
    expanded = merged["labels"]
    # Reference text, reference audio frames, reference EOS, target text are all ignored
    assert (expanded[0, :5, :] == IGNORE_INDEX).all()
    # Target audio frames match exact codebook IDs
    assert expanded[0, 5:8, :].tolist() == [
        [30, 31, 32, 33],
        [34, 35, 36, 37],
        [38, 39, 40, 41],
    ]
    # Only target EOS predicts backbone_eos_token_id on codebook 0
    assert expanded[0, 8, :].tolist() == [777, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    # Legacy single-segment labels remain identical
    legacy_ids = torch.tensor([[3, 20, 20, 21]], dtype=torch.long)
    legacy_vals = torch.tensor([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=torch.long)
    legacy_labels = make_supervised_labels(legacy_ids, CONFIG)
    legacy_merged = BreezeForConditionalGeneration._merge_input_ids_with_input_values(
        fake, input_ids=legacy_ids, input_values=legacy_vals, labels=legacy_labels
    )
    assert (legacy_merged["labels"][0, 0, :] == IGNORE_INDEX).all()
    assert legacy_merged["labels"][0, 1:3, :].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert legacy_merged["labels"][0, 3, :].tolist() == [
        777,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
    ]


def test_build_supervised_example_ref_edit_template(tmp_path) -> None:
    class _StubTokenizer:
        vocab = {"<|AUDIO|>": 20, "<|audio_eos|>": 21}

        def __call__(self, text: str, add_special_tokens=True, return_tensors=None):
            ids = []
            i = 0
            while i < len(text):
                if text.startswith("<|AUDIO|>", i):
                    ids.append(20)
                    i += len("<|AUDIO|>")
                elif text.startswith("<|audio_eos|>", i):
                    ids.append(21)
                    i += len("<|audio_eos|>")
                else:
                    ids.append((ord(text[i]) % 15) + 1)
                    i += 1
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            return {"input_ids": ids}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(
                "<|AUDIO|>" if x == 20 else "<|audio_eos|>" if x == 21 else chr(ord("a") + x)
                for x in ids
            )

    tok = _StubTokenizer()
    ref_codes = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    tgt_codes = torch.tensor([[9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]], dtype=torch.long)
    example = build_supervised_example(
        tok,
        None,
        CONFIG,
        audio_path=tmp_path / "target.wav",
        transcript="hello",
        instruction="softly",
        ref_audio_path=tmp_path / "ref.wav",
        ref_transcript="hi",
        audio_codes=tgt_codes,
        ref_audio_codes=ref_codes,
    )
    summary = example_summary(example, CONFIG)
    assert example["text_ids_len"].numel() == 2
    assert summary["audio_frames"] == 5
    assert summary["prompt_audio_frames"] == 2
    assert summary["supervised_audio_positions"] == 3
    assert summary["audio_eos_positions"] == 2
    assert summary["supervised_audio_eos_positions"] == 1


def test_read_manifest_supports_optional_instruction_and_reference(tmp_path) -> None:
    a = tmp_path / "a.wav"
    ref = tmp_path / "ref.wav"
    a.write_bytes(b"RIFF")
    ref.write_bytes(b"RIFF")
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        "\n".join(
            [
                '{"audio":"a.wav","text":"纯台词"}',
                '{"audio":"a.wav","text":"带指令","instruction":"轻快俏皮"}',
                '{"audio":"a.wav","text":"参考克隆","ref_audio":"ref.wav","ref_text":"参考台词"}',
                '{"audio":"a.wav","text":"参考改语气","instruction":"声音放轻","ref_audio":"ref.wav","ref_text":"参考台词"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = read_manifest(manifest)
    assert [template_name_for_row(r) for r in rows] == [
        "tts_plain",
        "tts_instruction",
        "ref_clone_tata",
        "ref_edit_tata",
    ]
    assert rows[0].instruction == ""
    assert rows[0].ref_audio is None
    assert rows[3].ref_audio == ref
    assert rows[3].ref_text == "参考台词"

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"audio":"a.wav","text":"缺少参考文本","ref_audio":"ref.wav"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ref_audio and ref_text"):
        read_manifest(bad)
