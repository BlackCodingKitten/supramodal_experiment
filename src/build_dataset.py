import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ANNOTATIONS_DIR = RAW_DIR / "data"
OUTPUT_DIR = ROOT / "dataset" 

TASK = "04_temporal/count"

WORD_TO_NUM = {
    "zero": 0,
    "once": 1,
    "one": 1,
    "twice": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def load_samples(modality: str, task: str = TASK) -> list[dict[str, Any]]:
    """Carica e filtra le annotazioni per modalità e subtask."""
    file_path = ANNOTATIONS_DIR / f"{modality}_text.jsonl"
    if not file_path.is_file():
        raise FileNotFoundError(f"File annotazioni non trovato: {file_path}")

    samples = []
    with file_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            if sample.get("subtask") == task:
                samples.append(sample)

    return samples


def extract_numerosity(sample: dict[str, Any]) -> int:
    """Estrae il conteggio intero dall'opzione di risposta corretta."""
    answer_key = sample["correct_answer"]
    answer_text = sample["options"][answer_key]["input"].strip().lower()

    if answer_text in ("once", "twice"):
        return WORD_TO_NUM[answer_text]

    match = re.fullmatch(r"([a-z0-9]+)\s+times?", answer_text)
    if match:
        token = match.group(1)
        if token.isdigit():
            return int(token)
        if token in WORD_TO_NUM:
            return WORD_TO_NUM[token]

    raise ValueError(f"Formato risposta non riconosciuto: {answer_text!r}")



def index_samples(
    samples: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Indicizza gli stimoli e gestisce le annotazioni duplicate."""

    from collections import defaultdict

    grouped = defaultdict(list)

    for sample in samples:
        stimulus = Path(sample["conditions"]["input"])
        event_id = stimulus.with_suffix("").as_posix()
        grouped[event_id].append(sample)

    indexed: dict[str, dict[str, Any]] = {}

    duplicate_groups = 0
    removed_duplicates = 0
    conflicting_groups = 0
    malformed_groups = 0
    excluded_annotations = 0

    for event_id, group in grouped.items():

        if len(group) > 1:
            duplicate_groups += 1

        # Estrazione delle numerosità
        try:
            labels = {
                extract_numerosity(sample)
                for sample in group
            }
        except (ValueError, KeyError, TypeError) as err:
            malformed_groups += 1
            excluded_annotations += len(group)
            print(f"[MALFORMED] {event_id}: {err}")
            continue

        # Verifica dei percorsi
        paths = {
            Path(sample["conditions"]["input"]).as_posix()
            for sample in group
        }

        # Esclusione degli stimoli ambigui
        if len(labels) != 1 or len(paths) != 1:
            conflicting_groups += 1
            excluded_annotations += len(group)

            print(f"\n[CONFLICT] {event_id}")
            print(f"  Numerosità: {sorted(labels)}")
            print(f"  Percorsi: {sorted(paths)}")

            continue

        # Conservazione di una sola annotazione
        indexed[event_id] = group[0]

        removed_duplicates += len(group) - 1

    print("\n" + "=" * 60)
    print("REPORT DEDUPLICAZIONE")
    print("=" * 60)
    print(f"Campioni originali:       {len(samples)}")
    print(f"Gruppi duplicati:         {duplicate_groups}")
    print(f"Duplicati rimossi:        {removed_duplicates}")
    print(f"Gruppi discordanti:       {conflicting_groups}")
    print(f"Gruppi malformati:        {malformed_groups}")
    print(f"Annotazioni escluse:      {excluded_annotations}")
    print(f"Eventi unici validi:      {len(indexed)}")

    return indexed



def build_paired_dataset() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Caricamento annotazioni
    audio_samples = load_samples("audio")
    video_samples = load_samples("video")

    print(f"Campioni audio ({TASK}): {len(audio_samples)}")
    print(f"Campioni video ({TASK}): {len(video_samples)}")

    # 2. Indicizzazione e allineamento per event_id
    audio_index = index_samples(audio_samples)
    video_index = index_samples(video_samples)

    audio_ids = set(audio_index)
    video_ids = set(video_index)
    shared_ids = sorted(audio_ids & video_ids)

    print(f"Eventi abbinati: {len(shared_ids)}")
    print(f"Eventi solo audio: {len(audio_ids - video_ids)}")
    print(f"Eventi solo video: {len(video_ids - audio_ids)}")

    # 3. Validazione e costruzione record
    records: list[dict[str, Any]] = []
    missing_files: list[str] = []
    inconsistent_labels: list[str] = []
    malformed_labels: list[tuple[str, str]] = []

    for event_id in shared_ids:
        audio = audio_index[event_id]
        video = video_index[event_id]

        try:
            n_audio = extract_numerosity(audio)
            n_video = extract_numerosity(video)
        except ValueError as err:
            malformed_labels.append((event_id, str(err)))
            continue

        if n_audio != n_video:
            inconsistent_labels.append(event_id)
            continue

        audio_path = RAW_DIR / audio["conditions"]["input"]
        video_path = RAW_DIR / video["conditions"]["input"]

        if not audio_path.is_file() or not video_path.is_file():
            missing_files.append(event_id)
            continue

        records.append({
            "event_id": event_id,
            "audio_path": audio_path.relative_to(ROOT).as_posix(),
            "video_path": video_path.relative_to(ROOT).as_posix(),
            "numerosity": n_audio,
            "operation": "count",
        })

    # 4. Salvataggio CSV
    output_file = OUTPUT_DIR / "count_pairs.csv"
    fieldnames = ["event_id", "audio_path", "video_path", "numerosity", "operation"]

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # 5. Report finale
    print("\nVALIDAZIONE DATASET")
    print(f"Coppie valide:          {len(records)}")
    print(f"File mancanti:          {len(missing_files)}")
    print(f"Etichette discordanti:  {len(inconsistent_labels)}")
    print(f"Etichette malformate:   {len(malformed_labels)}")

    if records:
        distribution = Counter(row["numerosity"] for row in records)
        print("\nDISTRIBUZIONE NUMEROSITÀ")
        for number, count in sorted(distribution.items()):
            print(f"{number:3d} ripetizioni: {count:3d} coppie")

        print("\nINTERVALLO NUMEROSITÀ")
        print(f"Minimo:  {min(distribution)}")
        print(f"Massimo: {max(distribution)}")

        print("\nPRIME 5 COPPIE")
        for row in records[:5]:
            print(f"- {row['event_id']}: {row['numerosity']}")

    print(f"\nDataset salvato in: {output_file}")


if __name__ == "__main__":
    build_paired_dataset()