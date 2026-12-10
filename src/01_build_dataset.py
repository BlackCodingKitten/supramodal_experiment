import json
from pathlib import Path

import pandas as pd

from config import ANNOTATIONS_DIR, DATASET_DIR, DATASET_PATH, MEDIA_DIR, ROOT, SEED, extract_source_groups, set_global_seed


def _load_annotation_records(annotations_dir: Path) -> pd.DataFrame:
    if not annotations_dir.exists():
        raise FileNotFoundError(
            f"Directory annotazioni non trovata: {annotations_dir}\n"
            "Popola data/raw/annotations e data/raw/media/ExtremCountAV prima di eseguire 01_build_dataset.py."
        )

    records: list[dict] = []
    for path in sorted(annotations_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            for row in df.to_dict(orient="records"):
                records.append(row)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                records.extend(payload)
            elif isinstance(payload, dict):
                for k, v in payload.items():
                    if isinstance(v, dict):
                        records.append({"event_id": k, **v})
                    else:
                        records.append({"event_id": k, "numerosity": v})

    if not records:
        raise RuntimeError(f"Nessuna annotazione CSV/JSON valida trovata in {annotations_dir}.")

    df_raw = pd.DataFrame(records)
    id_col = next((c for c in ("event_id", "id", "clip_id", "video_id") if c in df_raw.columns), None)
    num_col = next((c for c in ("numerosity", "count", "label", "repeats") if c in df_raw.columns), None)
    if id_col is None or num_col is None:
        raise KeyError(f"Colonne ID o numerosità non trovate nelle annotazioni: {list(df_raw.columns)}")

    out = pd.DataFrame({
        "event_id": df_raw[id_col].astype(str).str.strip(),
        "numerosity": pd.to_numeric(df_raw[num_col], errors="coerce"),
    }).dropna(subset=["event_id", "numerosity"])
    out["numerosity"] = out["numerosity"].astype(int)
    return out.drop_duplicates("event_id").sort_values("event_id").reset_index(drop=True)


def build_dataset(
    annotations_dir: Path = ANNOTATIONS_DIR,
    media_dir: Path = MEDIA_DIR,
    output_path: Path = DATASET_PATH,
) -> pd.DataFrame:
    set_global_seed(SEED)
    ann = _load_annotation_records(annotations_dir)

    rows = []
    for row in ann.itertuples(index=False):
        eid = str(row.event_id)
        rel_stem = eid[5:] if eid.startswith("Data/") else eid
        wav_path = media_dir / f"{rel_stem}.wav"
        mp4_path = media_dir / f"{rel_stem}.mp4"
        if wav_path.exists() and mp4_path.exists():
            rows.append({
                "event_id": eid,
                "audio_path": wav_path.relative_to(ROOT).as_posix(),
                "video_path": mp4_path.relative_to(ROOT).as_posix(),
                "numerosity": int(row.numerosity),
            })

    if not rows:
        raise RuntimeError("Nessuna coppia audio (.wav) + video (.mp4) trovata corrispondente alle annotazioni.")

    df = pd.DataFrame(rows)
    df["source_group"] = extract_source_groups(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset salvato in {output_path}: {len(df)} coppie ({df['source_group'].nunique()} gruppi sorgente).")
    return df


if __name__ == "__main__":
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    build_dataset()