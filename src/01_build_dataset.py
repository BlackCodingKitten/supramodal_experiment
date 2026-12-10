import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from config import ANNOTATIONS_DIR, DATASET_DIR, DATASET_PATH, MEDIA_DIR, ROOT

TASK = "04_temporal/count"
WORD_TO_NUM = {
    "zero": 0, "once": 1, "one": 1, "twice": 2, "two": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}


def resolve_media_path(raw_input: str) -> Path:
    rel = Path(raw_input)
    if rel.parts and rel.parts[0] == "Data":
        rel = Path(*rel.parts[1:])
    return MEDIA_DIR / rel


def load_samples(modality: str) -> list[dict[str, Any]]:
    file_path = ANNOTATIONS_DIR / f"{modality}_text.jsonl"
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    with file_path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip() and json.loads(line).get("subtask") == TASK
        ]


def extract_numerosity(sample: dict[str, Any]) -> int:
    text = sample["options"][sample["correct_answer"]]["input"].strip().lower()
    if text in ("once", "twice"):
        return WORD_TO_NUM[text]
    match = re.fullmatch(r"([a-z0-9]+)\s+times?", text)
    if match:
        tok = match.group(1)
        if tok.isdigit():
            return int(tok)
        if tok in WORD_TO_NUM:
            return WORD_TO_NUM[tok]
    raise ValueError(f"Formato risposta non riconosciuto: {text!r}")


def index_samples(samples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        event_id = Path(sample["conditions"]["input"]).with_suffix("").as_posix()
        grouped[event_id].append(sample)

    indexed: dict[str, dict[str, Any]] = {}
    for event_id, group in grouped.items():
        try:
            labels = {extract_numerosity(s) for s in group}
        except (ValueError, KeyError, TypeError):
            continue
        paths = {Path(s["conditions"]["input"]).as_posix() for s in group}
        if len(labels) == 1 and len(paths) == 1:
            indexed[event_id] = group[0]
    return indexed


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    audio_idx = index_samples(load_samples("audio"))
    video_idx = index_samples(load_samples("video"))
    shared_ids = sorted(set(audio_idx) & set(video_idx))

    records: list[dict[str, Any]] = []
    for event_id in shared_ids:
        n_audio = extract_numerosity(audio_idx[event_id])
        n_video = extract_numerosity(video_idx[event_id])
        if n_audio != n_video:
            continue
        audio_path = resolve_media_path(audio_idx[event_id]["conditions"]["input"])
        video_path = resolve_media_path(video_idx[event_id]["conditions"]["input"])
        if audio_path.is_file() and video_path.is_file():
            records.append({
                "event_id": event_id,
                "audio_path": audio_path.relative_to(ROOT).as_posix(),
                "video_path": video_path.relative_to(ROOT).as_posix(),
                "numerosity": n_audio,
                "operation": "count",
            })

    with DATASET_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["event_id", "audio_path", "video_path", "numerosity", "operation"])
        writer.writeheader()
        writer.writerows(records)

    dist = sorted(Counter(r["numerosity"] for r in records).items())
    print(f"Salvato {DATASET_PATH} | Coppie valide: {len(records)} | Distribuzione: {dict(dist)}")


if __name__ == "__main__":
    main()