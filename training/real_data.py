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


@dataclass(frozen=True)
class ManifestRow:
    line_number: int
    audio: Path
    text: str
    instruction: str = ""
    ref_audio: Path | None = None
    ref_text: str = ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_row_key(row: ManifestRow, seed: int) -> str:
    payload = (
        f"{seed}\0{row.audio}\0{row.text}\0{row.instruction}\0"
        f"{row.ref_audio or ''}\0{row.ref_text}"
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _resolve_manifest_path(raw: str, manifest_path: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (manifest_path.parent / path)


def read_manifest(path: Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = json.loads(line)
            audio = _resolve_manifest_path(str(value["audio"]), path)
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

            raw_ref_audio = value.get("ref_audio")
            raw_ref_text = value.get("ref_text")
            has_ref_audio = (
                isinstance(raw_ref_audio, str) and bool(raw_ref_audio.strip())
            )
            has_ref_text = (
                isinstance(raw_ref_text, str) and bool(raw_ref_text.strip())
            )
            if has_ref_audio != has_ref_text:
                raise ValueError(
                    f"ref_audio and ref_text must be provided together at "
                    f"{path}:{line_number}"
                )

            ref_audio: Path | None = None
            ref_text = ""
            if has_ref_audio:
                ref_audio = _resolve_manifest_path(raw_ref_audio.strip(), path)
                if not ref_audio.is_file():
                    raise FileNotFoundError(
                        f"missing ref_audio at {path}:{line_number}: {ref_audio}"
                    )
                ref_text = raw_ref_text.strip()

            rows.append(
                ManifestRow(
                    line_number=line_number,
                    audio=audio,
                    text=text,
                    instruction=instruction,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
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


def template_name_for_row(row: ManifestRow) -> str:
    has_ref = row.ref_audio is not None
    has_ins = bool(row.instruction)
    if has_ref:
        return "ref_edit_tata" if has_ins else "ref_clone_tata"
    return "tts_instruction" if has_ins else "tts_plain"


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


def build_split(
    *,
    split: str,
    rows: list[ManifestRow],
    output_root: Path,
    tokenizer: Any,
    audio_tokenizer: Any,
    config: Any,
    speaker: str,
    audio_code_cache: dict[Path, torch.Tensor] | None = None,
) -> list[dict[str, Any]]:
    split_root = output_root / split
    split_root.mkdir(parents=True, exist_ok=False)
    code_cache = audio_code_cache if audio_code_cache is not None else {}
    receipt_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        instruction = row.instruction or None
        ref_codes = (
            _encode_audio_cached(audio_tokenizer, row.ref_audio, code_cache)
            if row.ref_audio is not None
            else None
        )
        target_codes = (
            _encode_audio_cached(audio_tokenizer, row.audio, code_cache)
            if row.audio in code_cache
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
            ref_audio_path=row.ref_audio,
            ref_transcript=row.ref_text or None,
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
            "template": template_name_for_row(row),
            "example": example_summary(example, config),
        }
        if instruction is not None:
            entry["instruction_sha256"] = hashlib.sha256(
                instruction.encode()
            ).hexdigest()
        if row.ref_audio is not None:
            entry["ref_audio"] = str(row.ref_audio)
            entry["ref_audio_sha256"] = sha256_file(row.ref_audio)
        receipt_rows.append(entry)
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f"{split}: prepared {index + 1}/{len(rows)}", flush=True)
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
            audio_code_cache=audio_code_cache,
        ),
    }
    del audio_tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "schema_version": 1,
        "status": "deterministic_supervised_cache_complete",
        "source": {
            "repository": str(source_root),
            "revision": revision,
            "model_root": str(args.model_root),
            "train_manifest": str(args.train_manifest),
            "train_manifest_sha256": sha256_file(args.train_manifest),
            "validation_manifest": str(args.validation_manifest),
            "validation_manifest_sha256": sha256_file(args.validation_manifest),
        },
        "selection": {
            "seed": args.seed,
            "train_limit": args.train_limit,
            "validation_limit": args.validation_limit,
            "speaker": args.speaker,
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
