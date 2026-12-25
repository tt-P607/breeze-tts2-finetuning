from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from breeze_infer.templates import (
    INSTRUCTION_BOS,
    INSTRUCTION_EOS,
    _prepare_one,
)

IGNORE_INDEX = -100


def normalize_audio_tokens(audio_tokens: torch.Tensor) -> torch.Tensor:
    """Normalize discrete codec IDs to the dtype required by embedding and labels."""

    if audio_tokens.ndim != 3:
        raise ValueError(
            "audio tokens must have shape (batch, frames, codebooks), "
            f"got shape={tuple(audio_tokens.shape)}"
        )
    if audio_tokens.is_floating_point() or audio_tokens.is_complex():
        raise TypeError(f"audio tokens must be integer IDs, got {audio_tokens.dtype}")
    return audio_tokens.to(dtype=torch.long)


def make_supervised_labels(
    input_ids: torch.Tensor,
    model_config: Any,
    *,
    prompt_audio_frames: int = 0,
    prompt_audio_eos: int = 0,
) -> torch.Tensor:
    """Build the 2D label contract expected by Breeze's merge helper.

    Breeze expands these labels to all codebooks inside
    ``_merge_input_ids_with_input_values``. Target audio placeholders become
    the actual target codec IDs, while text and any preceding reference-audio
    prompt frames remain ignored (``-100``). When reference audio is present,
    the target audio EOS position is marked with ``audio_eos_token_id`` so only
    the target EOS receives backbone EOS supervision.
    """

    if input_ids.ndim != 2:
        raise ValueError(
            f"input_ids must be rank 2, got shape={tuple(input_ids.shape)}"
        )
    if prompt_audio_frames < 0 or prompt_audio_eos < 0:
        raise ValueError("prompt audio counts must be non-negative")

    audio_token_id = int(model_config.audio_token_id)
    audio_eos_token_id = int(model_config.audio_eos_token_id)
    audio_mask = input_ids.eq(audio_token_id)
    eos_mask = input_ids.eq(audio_eos_token_id)

    total_audio_frames = int(audio_mask.sum().item())
    if total_audio_frames == 0:
        raise ValueError("supervised example contains no audio placeholder tokens")
    if prompt_audio_frames >= total_audio_frames:
        raise ValueError(
            "prompt_audio_frames must leave at least one supervised target frame: "
            f"prompt={prompt_audio_frames} total={total_audio_frames}"
        )

    expected_eos_per_row = prompt_audio_eos + 1
    if int(eos_mask.sum().item()) != input_ids.shape[0] * expected_eos_per_row:
        if prompt_audio_eos == 0:
            raise ValueError(
                "each supervised example must contain exactly one audio EOS token; "
                f"batch={input_ids.shape[0]} eos_count={int(eos_mask.sum().item())}"
            )
        raise ValueError(
            f"each supervised example must contain {expected_eos_per_row} audio EOS "
            f"tokens; batch={input_ids.shape[0]} eos_count={int(eos_mask.sum().item())}"
        )

    labels = torch.full_like(input_ids, IGNORE_INDEX)
    if prompt_audio_frames == 0 and prompt_audio_eos == 0:
        labels[audio_mask] = audio_token_id
        return labels

    for batch_idx in range(input_ids.shape[0]):
        audio_positions = audio_mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)
        if audio_positions.numel() <= prompt_audio_frames:
            raise ValueError(
                "row has no target audio frames after masking prompt frames"
            )
        labels[batch_idx, audio_positions[prompt_audio_frames:]] = audio_token_id

        eos_positions = eos_mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)
        if eos_positions.numel() != expected_eos_per_row:
            raise ValueError(
                f"row {batch_idx} has {eos_positions.numel()} audio EOS tokens, "
                f"expected {expected_eos_per_row}"
            )
        labels[batch_idx, eos_positions[-1]] = audio_eos_token_id
    return labels


def _audio_segment(
    audio_path: str | Path,
    *,
    audio_codes: torch.Tensor | None = None,
    append_eos: bool = True,
) -> dict[str, Any]:
    segment: dict[str, Any] = {
        "type": "audio",
        "audio_path": str(audio_path),
        "append_eos": append_eos,
    }
    if audio_codes is not None:
        segment["audio_codes"] = audio_codes
    return segment


def build_supervised_example(
    tokenizer: Any,
    audio_tokenizer: Any,
    model_config: Any,
    *,
    audio_path: str | Path,
    transcript: str,
    speaker: str = "S0",
    instruction: str | None = None,
    ref_audio_path: str | Path | None = None,
    ref_transcript: str | None = None,
    audio_codes: torch.Tensor | None = None,
    ref_audio_codes: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Create one teacher-forced example aligned with Breeze's inference templates."""

    audio_path = Path(audio_path)
    if audio_codes is None and not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    transcript = transcript.strip()
    if not transcript:
        raise ValueError("transcript must not be empty")

    has_ref_audio = ref_audio_path is not None or ref_audio_codes is not None
    has_ref_text = bool(isinstance(ref_transcript, str) and ref_transcript.strip())
    if has_ref_audio != has_ref_text:
        raise ValueError("ref_audio_path and ref_transcript must be provided together")
    if ref_audio_path is not None:
        ref_audio_path = Path(ref_audio_path)
        if ref_audio_codes is None and not ref_audio_path.is_file():
            raise FileNotFoundError(ref_audio_path)

    cleaned_instruction = (
        instruction.strip()
        if isinstance(instruction, str) and instruction.strip()
        else None
    )
    prefix = speaker if speaker.startswith("[") else f"[{speaker}]"
    if cleaned_instruction is not None:
        target_text = (
            f"{prefix}{INSTRUCTION_BOS}{cleaned_instruction}"
            f"{INSTRUCTION_EOS}{transcript}"
        )
    else:
        target_text = f"{prefix}{transcript}"

    segments: list[dict[str, Any]] = []
    prompt_audio_frames = 0
    prompt_audio_eos = 0
    if has_ref_audio:
        assert ref_transcript is not None
        if ref_audio_codes is None:
            assert ref_audio_path is not None
            from breeze_infer.audio import encode_prompt_audio

            ref_audio_codes = encode_prompt_audio(audio_tokenizer, str(ref_audio_path))
        prompt_audio_frames = int(ref_audio_codes.shape[0])
        if prompt_audio_frames <= 0:
            raise ValueError("reference audio produced zero codec frames")
        prompt_audio_eos = 1
        segments.append({"type": "text", "text": f"{prefix}{ref_transcript.strip()}"})
        segments.append(
            _audio_segment(
                ref_audio_path or Path("ref_audio"),
                audio_codes=ref_audio_codes,
                append_eos=True,
            )
        )

    segments.append({"type": "text", "text": target_text})
    segments.append(
        _audio_segment(audio_path, audio_codes=audio_codes, append_eos=True)
    )

    prepared = _prepare_one(tokenizer, audio_tokenizer, model_config, segments)

    input_ids = prepared["input_ids"]
    audio_tokens = normalize_audio_tokens(prepared["audio_tokens"])
    labels = make_supervised_labels(
        input_ids,
        model_config,
        prompt_audio_frames=prompt_audio_frames,
        prompt_audio_eos=prompt_audio_eos,
    )
    placeholder_count = int(input_ids.eq(int(model_config.audio_token_id)).sum().item())
    frame_count = int(audio_tokens.shape[1])
    if placeholder_count != frame_count:
        raise ValueError(
            "audio placeholder and target frame counts differ: "
            f"placeholders={placeholder_count} frames={frame_count}"
        )
    if audio_tokens.shape[-1] != int(model_config.num_codebooks):
        raise ValueError(
            "unexpected codebook count: "
            f"expected={model_config.num_codebooks} actual={audio_tokens.shape[-1]}"
        )

    return {
        "input_ids": input_ids.cpu(),
        "attention_mask": prepared["attention_mask"].cpu(),
        "text_ids_mask": prepared["text_ids_mask"].cpu(),
        "text_ids_len": prepared["text_ids_len"].cpu(),
        "input_values": audio_tokens.cpu(),
        "labels": labels.cpu(),
    }


def example_summary(
    example: dict[str, torch.Tensor], model_config: Any
) -> dict[str, Any]:
    input_ids = example["input_ids"]
    labels = example["labels"]
    audio_token_id = int(model_config.audio_token_id)
    audio_eos_token_id = int(model_config.audio_eos_token_id)
    supervised_frames = int(labels.eq(audio_token_id).sum().item())
    total_frames = int(example["input_values"].shape[1])
    explicit_eos = int(labels.eq(audio_eos_token_id).sum().item())
    total_eos = int(input_ids.eq(audio_eos_token_id).sum().item())
    return {
        "sequence_length": int(input_ids.shape[1]),
        "audio_frames": total_frames,
        "prompt_audio_frames": total_frames - supervised_frames,
        "num_codebooks": int(example["input_values"].shape[2]),
        "supervised_audio_positions": supervised_frames,
        "ignored_positions": int(labels.eq(IGNORE_INDEX).sum().item()),
        "audio_eos_positions": total_eos,
        "supervised_audio_eos_positions": explicit_eos if explicit_eos > 0 else total_eos,
    }
