import hashlib
import json
import re
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import av
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/WeMM-Video-2B"
DATA = ROOT / "dataset/count_pairs.csv"
OUT = ROOT / "output/pilota"

PROMPT = "How many times does the action repeat? Respond with a single integer."
VIDEO = {"fps": 8.0, "max_frames": 256, "total_pixels": 8388608}
MAX_TOKENS = 16


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model: Any, processor: Any, path: Path, modality: str) -> str:
    # Il tipo video carica soltanto i frame; la traccia audio resta esclusa.
    media: dict[str, Any] = {"type": modality, modality: str(path)}
    if modality == "video":
        media.update(VIDEO)

    messages = [{"role": "user", "content": [media, {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(device=model.device, dtype=model.dtype)

    # Greedy decoding: stessa procedura per entrambi gli input.
    output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
    generated_ids = output[0, inputs.input_ids.shape[1]:]
    return processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def replace_decoders(processor: Any) -> None:
    module = import_module(type(processor).__module__)
    media = import_module(f"{module.__package__}.wemm_media")

    # Manteniamo il resampling originale di WeMM, bypassando torchcodec.
    def decode_audio(path: str | Path) -> Any:
        samples, sr = sf.read(path, dtype="float32", always_2d=True)
        return media.decode_audio((samples.mean(axis=1), sr))

    def decode_video(path: str | Path, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        # Recuperiamo il frame rate e il numero di frame.
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 0.0)
            if fps <= 0:
                raise ValueError(f"FPS non valido per il video: {path}")

            total = stream.frames
            if not total:
                total = sum(1 for _ in container.decode(video=0))

        # Usiamo la politica di campionamento originale del modello.
        count = media.video_frame_count(total, fps, kwargs)
        indices = np.linspace(0, total - 1, count, dtype=int).tolist()
        selected = set(indices)
        frames: dict[int, np.ndarray] = {}

        # Decodifichiamo esclusivamente la componente visiva.
        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in selected:
                    frames[i] = frame.to_ndarray(format="rgb24")
                if i == indices[-1]:
                    break

        stacked = np.stack([frames[i] for i in indices])
        metadata = {
            "total_num_frames": total,
            "fps": fps,
            "frames_indices": indices,
            "duration": total / fps,
            "width": stacked.shape[2],
            "height": stacked.shape[1],
            "video_backend": "pyav",
        }
        return stacked, metadata

    # Sostituiamo i decoder nel processor, senza modificare i file del modello.
    module.decode_audio = decode_audio
    module.decode_video = decode_video


def summarize(results: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(results)
    if "error" not in df.columns:
        df["error"] = None

    df["corrupted"] = df["error"].notna()
    df["evaluated"] = ~df["corrupted"]
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    df["valid"] = df["prediction"].notna()
    df["valid_on_evaluated"] = np.where(df["corrupted"], np.nan, df["valid"].astype(float))
    df["absolute_error"] = (df["prediction"] - df["numerosity"]).abs()

    # I file corrotti vengono esclusi dal denominatore dell'accuracy;
    # le risposte non numeriche su file validi restano False (errori).
    df.loc[df["corrupted"], "correct"] = np.nan
    df["correct"] = df["correct"].astype("float64")

    df.to_csv(OUT / "predictions.csv", index=False)
    df.loc[df["corrupted"], ["event_id", "modality", "path", "numerosity", "error"]].to_csv(
        OUT / "corrupted_files.csv", index=False
    )

    metrics = {
        "n_total": ("event_id", "size"),
        "n_evaluated": ("evaluated", "sum"),
        "n_corrupted": ("corrupted", "sum"),
        "accuracy": ("correct", "mean"),
        "valid_rate": ("valid_on_evaluated", "mean"),
        "mae": ("absolute_error", "mean"),
        "mean_seconds": ("seconds", "mean"),
    }
    summary = df.groupby("modality").agg(**metrics)
    df.groupby(["modality", "numerosity"]).agg(**metrics).to_csv(OUT / "by_numerosity.csv")

    pairs = df.pivot(index="event_id", columns="modality", values="prediction")
    correct = df.pivot(index="event_id", columns="modality", values="correct")
    corrupted = df.pivot(index="event_id", columns="modality", values="corrupted")

    if {"audio", "video"}.issubset(pairs.columns):
        pair_corrupted = corrupted[["audio", "video"]].fillna(True).any(axis=1)
        eval_mask = ~pair_corrupted
        valid = eval_mask & pairs[["audio", "video"]].notna().all(axis=1)
        agree = valid & pairs["audio"].eq(pairs["video"])

        n_corrupted_pairs = int(pair_corrupted.sum())
        n_evaluated_pairs = int(eval_mask.sum())
        valid_pairs = int(valid.sum())
        agreement_evaluated = float(agree[eval_mask].mean()) if eval_mask.any() else None
        agreement_valid = float(agree[valid].mean()) if valid.any() else None
        both_correct = (
            float(correct.loc[eval_mask, ["audio", "video"]].fillna(0.0).astype(bool).all(axis=1).mean())
            if eval_mask.any()
            else None
        )
    else:
        n_corrupted_pairs = 0
        n_evaluated_pairs = 0
        valid_pairs = 0
        agreement_evaluated = None
        agreement_valid = None
        both_correct = None

    report = {
        "n_pairs_total": len(pairs),
        "n_pairs_evaluated": n_evaluated_pairs,
        "n_pairs_corrupted": n_corrupted_pairs,
        "by_modality": json.loads(summary.to_json(orient="index")),
        "valid_pairs": valid_pairs,
        "agreement_evaluated_pairs": agreement_evaluated,
        "agreement_valid_pairs": agreement_valid,
        "both_correct_rate": both_correct,
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA)
    if data.empty or not data["event_id"].is_unique:
        raise ValueError("Il dataset deve contenere coppie non vuote con event_id univoci.")

    # Evito di mescolare risultati prodotti con dataset o impostazioni differenti.
    config = {
        "model": MODEL.name,
        "dtype": "bfloat16",
        "prompt": PROMPT,
        "video": VIDEO,
        "max_new_tokens": MAX_TOKENS,
        "do_sample": False,
        "enable_thinking": False,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }
    config_path = OUT / "config.json"
    log_path = OUT / "predictions.jsonl"

    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Configurazione diversa: archivia output/pilota prima di un nuovo run.")
    if log_path.exists() and not config_path.exists():
        raise ValueError("Predizioni esistenti senza configurazione.")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Riparto dalle predizioni (e dagli errori) già salvati, senza ricalcolarli.
    results = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if log_path.exists()
        else []
    )
    done = {(r["event_id"], r["modality"]) for r in results}
    jobs = [
        (row, modality)
        for row in data.itertuples(index=False)
        for modality in ("audio", "video")
        if (row.event_id, modality) not in done
    ]

    if jobs:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
        replace_decoders(processor)

        model = AutoModelForImageTextToText.from_pretrained(
            MODEL,
            trust_remote_code=True,
            local_files_only=True,
            dtype=dtype,
            device_map={"": device.index if device.type == "cuda" else "cpu"},
        ).eval()

        with log_path.open("a", encoding="utf-8") as f:
            for row, modality in tqdm(jobs, desc="WeMM-Video-2B", unit="input"):
                path = ROOT / getattr(row, f"{modality}_path")
                if not path.is_file():
                    raise FileNotFoundError(path)

                target = int(row.numerosity)
                sync_device(device)
                start = perf_counter()

                try:
                    answer = predict(model, processor, path, modality)
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:
                    sync_device(device)
                    elapsed = round(perf_counter() - start, 3)
                    error_msg = f"{type(exc).__name__}: {exc}"
                    tqdm.write(f"[SKIP] {row.event_id} ({modality}): {error_msg}")
                    result = {
                        "event_id": row.event_id,
                        "modality": modality,
                        "path": path.relative_to(ROOT).as_posix(),
                        "numerosity": target,
                        "answer": None,
                        "prediction": None,
                        "correct": None,
                        "error": error_msg,
                        "seconds": elapsed,
                    }
                else:
                    sync_device(device)
                    elapsed = round(perf_counter() - start, 3)
                    prediction = int(answer) if re.fullmatch(r"[0-9]+", answer) else None
                    result = {
                        "event_id": row.event_id,
                        "modality": modality,
                        "path": path.relative_to(ROOT).as_posix(),
                        "numerosity": target,
                        "answer": answer,
                        "prediction": prediction,
                        "correct": prediction == target,
                        "error": None,
                        "seconds": elapsed,
                    }

                f.write(json.dumps(result) + "\n")
                f.flush()
                results.append(result)

    summarize(results)


if __name__ == "__main__":
    main()