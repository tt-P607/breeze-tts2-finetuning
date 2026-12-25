from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from breeze_infer.audio import encode_prompt_audio
from training.model_loading import load_eager_config, load_tokenizer
from training.supervised_example import build_supervised_example, example_summary

CONDITIONING_MODES = ("plain", "instruction", "hybrid")


@dataclass(frozen=True)
class ManifestRow:
    line_number: int
    audio: Path
    text: str
    instruction: str = ""
    emotion: str = ""
    reverb: str = ""
    duration: float | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_row_key(row: ManifestRow, seed: int) -> str:
    payload = f"{seed}\0{row.audio}\0{row.text}".encode()
    return hashlib.sha256(payload).hexdigest()


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = json.loads(line)
            raw_audio = Path(value["audio"])
            audio = raw_audio if raw_audio.is_absolute() else (path.parent / raw_audio)
            text = str(value["text"]).strip()
            if not text:
                raise ValueError(f"empty transcript at {path}:{line_number}")
            if not audio.is_file():
                raise FileNotFoundError(
                    f"missing audio at {path}:{line_number}: {audio}"
                )
            raw_instruction = value.get("instruction")
            instruction = (
                str(raw_instruction).strip()
                if isinstance(raw_instruction, str)
                else ""
            )
            raw_emotion = value.get("emotion")
            emotion = (
                str(raw_emotion).strip() if isinstance(raw_emotion, str) else ""
            )
            raw_reverb = value.get("reverb")
            reverb = str(raw_reverb).strip() if isinstance(raw_reverb, str) else ""
            raw_duration = value.get("duration")
            duration = (
                float(raw_duration)
                if isinstance(raw_duration, (int, float))
                and not isinstance(raw_duration, bool)
                else None
            )
            rows.append(
                ManifestRow(
                    line_number=line_number,
                    audio=audio,
                    text=text,
                    instruction=instruction,
                    emotion=emotion,
                    reverb=reverb,
                    duration=duration,
                )
            )
    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    return rows


def select_rows(rows: list[ManifestRow], *, limit: int, seed: int) -> list[ManifestRow]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if limit > len(rows):
        raise ValueError(f"limit {limit} exceeds manifest rows {len(rows)}")
    return sorted(rows, key=lambda row: stable_row_key(row, seed))[:limit]


def select_reference_rows(
    target: ManifestRow,
    pool: list[ManifestRow],
    *,
    count: int,
    seed: int,
    prefer_different_emotion: bool = True,
) -> list[ManifestRow]:
    """Deterministically pick distinct, clean in-speaker reference rows."""

    if count <= 0:
        return []
    distinct = [row for row in pool if row.audio != target.audio]
    if not distinct:
        return []

    clean = [row for row in distinct if row.reverb != "明显混响"]
    candidates = clean if len(clean) >= count else distinct

    def sort_key(row: ManifestRow) -> tuple[int, int, str]:
        same_emotion = (
            1
            if prefer_different_emotion
            and target.emotion
            and row.emotion
            and row.emotion == target.emotion
            else 0
        )
        out_of_sweet_duration = (
            0
            if row.duration is None or 3.0 <= row.duration <= 7.8
            else 1
        )
        tie = hashlib.sha256(
            f"{seed}\0{target.audio}\0{row.audio}".encode()
        ).hexdigest()
        return (same_emotion, out_of_sweet_duration, tie)

    return sorted(candidates, key=sort_key)[:count]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic Breeze supervised-example cache"
    )
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=1024)
    parser.add_argument("--validation-limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speaker", default="S0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--conditioning-mode",
        choices=CONDITIONING_MODES,
        default="plain",
    )
    parser.add_argument("--validation-reference-manifest", type=Path)
    return parser.parse_args()


def _encode_audio_cached(
    audio_tokenizer: Any,
    audio_path: Path,
    cache: dict[Path, torch.Tensor],
) -> torch.Tensor:
    codes = cache.get(audio_path)
    if codes is None:
        codes = encode_prompt_audio(audio_tokenizer, str(audio_path)).cpu()
        cache[audio_path] = codes
    return codes


def _planned_views(
    *,
    split: str,
    rows: list[ManifestRow],
    conditioning_mode: str,
    seed: int,
    validation_reference: ManifestRow | None,
) -> list[tuple[ManifestRow, str, str | None, ManifestRow | None]]:
    """Expand manifest rows into deterministic template views."""

    planned: list[tuple[ManifestRow, str, str | None, ManifestRow | None]] = []
    if conditioning_mode == "plain":
        return [(row, "tts_plain", None, None) for row in rows]

    if conditioning_mode == "instruction":
        for row in rows:
            ins = row.instruction or None
            template = "tts_instruction" if ins else "tts_plain"
            planned.append((row, template, ins, None))
        return planned

    # hybrid: aligns training directly with Breeze's four inference templates
    if split == "validation":
        for idx, row in enumerate(rows):
            ins = row.instruction or None
            ref_row = validation_reference
            if ref_row is None or ref_row.audio == row.audio:
                picked = select_reference_rows(
                    row, rows, count=1, seed=seed + idx, prefer_different_emotion=True
                )
                ref_row = picked[0] if picked else None
            if ref_row is not None and ins is not None:
                planned.append((row, "ref_edit_tata", ins, ref_row))
            elif ins is not None:
                planned.append((row, "tts_instruction", ins, None))
            elif ref_row is not None:
                planned.append((row, "ref_clone_tata", None, ref_row))
            else:
                planned.append((row, "tts_plain", None, None))
        return planned

    for idx, row in enumerate(rows):
        ins = row.instruction or None
        refs = select_reference_rows(
            row, rows, count=3, seed=seed + idx * 17, prefer_different_emotion=True
        )
        if ins is not None:
            if len(refs) >= 1:
                planned.append((row, "ref_edit_tata", ins, refs[0]))
            if len(refs) >= 2:
                planned.append((row, "ref_edit_tata", ins, refs[1]))
            planned.append((row, "tts_instruction", ins, None))
            if len(refs) >= 3 and idx % 3 != 0:
                planned.append((row, "ref_clone_tata", None, refs[2]))
            else:
                planned.append((row, "tts_plain", None, None))
        else:
            if refs:
                planned.append((row, "ref_clone_tata", None, refs[0]))
            planned.append((row, "tts_plain", None, None))
    return planned


def build_split(
    *,
    split: str,
    rows: list[ManifestRow],
    output_root: Path,
    tokenizer: Any,
    audio_tokenizer: Any,
    config: Any,
    speaker: str,
    conditioning_mode: str = "plain",
    seed: int = 42,
    validation_reference: ManifestRow | None = None,
    audio_code_cache: dict[Path, torch.Tensor] | None = None,
) -> list[dict[str, Any]]:
    split_root = output_root / split
    split_root.mkdir(parents=True, exist_ok=False)
    code_cache = audio_code_cache if audio_code_cache is not None else {}
    views = _planned_views(
        split=split,
        rows=rows,
        conditioning_mode=conditioning_mode,
        seed=seed,
        validation_reference=validation_reference,
    )
    receipt_rows: list[dict[str, Any]] = []
    for index, (row, template_name, instruction, ref_row) in enumerate(views):
        target_codes = (
            _encode_audio_cached(audio_tokenizer, row.audio, code_cache)
            if conditioning_mode != "plain"
            else None
        )
        ref_codes = (
            _encode_audio_cached(audio_tokenizer, ref_row.audio, code_cache)
            if ref_row is not None
            else None
        )
        example = build_supervised_example(
            tokenizer,
            audio_tokenizer,
            config,
            audio_path=row.audio,
            transcript=row.text,
            speaker=speaker,
            instruction=instruction,
            ref_audio_path=ref_row.audio if ref_row is not None else None,
            ref_transcript=ref_row.text if ref_row is not None else None,
            audio_codes=target_codes,
            ref_audio_codes=ref_codes,
        )
        artifact = split_root / f"{index:06d}.pt"
        torch.save(example, artifact)
        entry: dict[str, Any] = {
            "index": index,
            "manifest_line": row.line_number,
            "artifact": str(artifact.relative_to(output_root)),
            "audio": str(row.audio),
            "audio_sha256": sha256_file(row.audio),
            "transcript_sha256": hashlib.sha256(row.text.encode()).hexdigest(),
            "template": template_name,
            "example": example_summary(example, config),
        }
        if instruction is not None:
            entry["instruction_sha256"] = hashlib.sha256(
                instruction.encode()
            ).hexdigest()
        if ref_row is not None:
            entry["ref_audio"] = str(ref_row.audio)
            entry["ref_audio_sha256"] = sha256_file(ref_row.audio)
        receipt_rows.append(entry)
        if (index + 1) % 100 == 0 or index + 1 == len(views):
            print(f"{split}: prepared {index + 1}/{len(views)}", flush=True)
    return receipt_rows


def main() -> int:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite cache: {args.output_root}")
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("real-data preparation requires an available CUDA device")

    partial_root = args.output_root.with_name(args.output_root.name + ".partial")
    if partial_root.exists():
        raise FileExistsError(f"stale partial cache requires review: {partial_root}")
    partial_root.mkdir(parents=True, exist_ok=False)

    source_root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty_paths = subprocess.check_output(
        ["git", "-C", str(source_root), "status", "--short"], text=True
    ).splitlines()
    if dirty_paths:
        raise RuntimeError(f"source repository must be clean: {dirty_paths}")

    train_rows = select_rows(
        read_manifest(args.train_manifest), limit=args.train_limit, seed=args.seed
    )
    validation_rows = select_rows(
        read_manifest(args.validation_manifest),
        limit=args.validation_limit,
        seed=args.seed + 1,
    )
    validation_reference: ManifestRow | None = None
    if args.validation_reference_manifest is not None:
        ref_rows = read_manifest(args.validation_reference_manifest)
        validation_reference = ref_rows[0]

    started_at = time.time()
    torch.cuda.set_device(args.device)
    config = load_eager_config(args.model_root)
    tokenizer = load_tokenizer(args.model_root)
    from qwen_tts import Qwen3TTSTokenizer

    audio_tokenizer = Qwen3TTSTokenizer.from_pretrained(
        str(args.model_root / "audio_tokenizer"), device_map=args.device
    )
    audio_code_cache: dict[Path, torch.Tensor] = {}
    splits = {
        "train": build_split(
            split="train",
            rows=train_rows,
            output_root=partial_root,
            tokenizer=tokenizer,
            audio_tokenizer=audio_tokenizer,
            config=config,
            speaker=args.speaker,
            conditioning_mode=args.conditioning_mode,
            seed=args.seed,
            audio_code_cache=audio_code_cache,
        ),
        "validation": build_split(
            split="validation",
            rows=validation_rows,
            output_root=partial_root,
            tokenizer=tokenizer,
            audio_tokenizer=audio_tokenizer,
            config=config,
            speaker=args.speaker,
            conditioning_mode=args.conditioning_mode,
            seed=args.seed + 1,
            validation_reference=validation_reference,
            audio_code_cache=audio_code_cache,
        ),
    }
    del audio_tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    source_info: dict[str, Any] = {
        "repository": str(source_root),
        "revision": revision,
        "model_root": str(args.model_root),
        "train_manifest": str(args.train_manifest),
        "train_manifest_sha256": sha256_file(args.train_manifest),
        "validation_manifest": str(args.validation_manifest),
        "validation_manifest_sha256": sha256_file(args.validation_manifest),
    }
    if args.validation_reference_manifest is not None:
        source_info["validation_reference_manifest"] = str(
            args.validation_reference_manifest
        )
        source_info["validation_reference_manifest_sha256"] = sha256_file(
            args.validation_reference_manifest
        )

    receipt = {
        "schema_version": 1,
        "status": "deterministic_supervised_cache_complete",
        "source": source_info,
        "selection": {
            "seed": args.seed,
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "speaker": args.speaker,
            "conditioning_mode": args.conditioning_mode,
            "train_examples": len(splits["train"]),
            "validation_examples": len(splits["validation"]),
        },
        "splits": splits,
        "runtime": {
            "elapsed_seconds": time.time() - started_at,
            "device": torch.cuda.get_device_name(args.device),
        },
        "interpretation_boundary": (
            "The cache binds selected manifest rows to supervised tensors. It does "
            "not establish transcript correctness, contributor identity, model "
            "quality, or split generalisation."
        ),
    }
    receipt_path = partial_root / "cache-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    partial_root.rename(args.output_root)
    print(json.dumps({"status": receipt["status"], "output": str(args.output_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
