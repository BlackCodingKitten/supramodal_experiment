import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from importlib.metadata import version
from tqdm import tqdm

from config import (
    MAX_NEW_TOKENS,
    METADATA_EXTRA_COLS,
    MODALITIES,
    PROMPT,
    ROOT,
    SEED,
    VIDEO_PARAMS,
    extract_source_groups,
    file_sha256,
    parse_args,
    require_files,
    set_global_seed,
)
from modeling import generate_response, get_runtime_metadata, load_model_and_processor, sync_device


def summarize(results: list[dict[str, Any]], dataset_df: pd.DataFrame, out_dir: Path) -> None:
    df = pd.DataFrame(results)
    df["error"] = df.get("error", pd.Series(dtype=object))
    df["corrupted"] = df["error"].notna()
    df["evaluated"] = ~df["corrupted"]
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    df["valid"] = df["prediction"].notna()
    df["valid_on_evaluated"] = np.where(df["corrupted"], np.nan, df["valid"].astype(float))
    df["absolute_error"] = (df["prediction"] - df["numerosity"]).abs()
    df["correct"] = df["correct"].astype("float64")
    df.loc[df["corrupted"], "correct"] = np.nan

    # Propaga in modo deterministico i metadati del dataset (source_group, stimulus_family, ecc.)
    meta_src = dataset_df.copy()
    if "source_group" not in meta_src.columns:
        meta_src["source_group"] = extract_source_groups(meta_src)
    extra_present = [c for c in METADATA_EXTRA_COLS if c in meta_src.columns and c not in df.columns]
    if extra_present:
        n_before = len(df)
        df = df.merge(meta_src[["event_id", *extra_present]], on="event_id", how="left", validate="many_to_one")
        if len(df) != n_before:
            raise RuntimeError("Merge metadati ha alterato il numero di righe in predictions.csv.")

    df.to_csv(out_dir / "predictions.csv", index=False)
    df.loc[df["corrupted"], ["event_id", "modality", "path", "numerosity", "error"]].to_csv(
        out_dir / "corrupted_files.csv", index=False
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
    df.groupby(["modality", "numerosity"]).agg(**metrics).to_csv(out_dir / "by_numerosity.csv")

    pairs = df.pivot(index="event_id", columns="modality", values="prediction")
    correct = df.pivot(index="event_id", columns="modality", values="correct")
    corrupted = df.pivot(index="event_id", columns="modality", values="corrupted")

    pair_corrupted = corrupted[list(MODALITIES)].fillna(True).any(axis=1)
    eval_mask = ~pair_corrupted
    valid = eval_mask & pairs[list(MODALITIES)].notna().all(axis=1)
    agree = valid & pairs["audio"].eq(pairs["video"])

    report = {
        "n_pairs_total": len(pairs),
        "n_pairs_evaluated": int(eval_mask.sum()),
        "n_pairs_corrupted": int(pair_corrupted.sum()),
        "by_modality": json.loads(summary.to_json(orient="index")),
        "valid_pairs": int(valid.sum()),
        "agreement_evaluated_pairs": float(agree[eval_mask].mean()) if eval_mask.any() else None,
        "agreement_valid_pairs": float(agree[valid].mean()) if valid.any() else None,
        "both_correct_rate": (
            float(correct.loc[eval_mask, list(MODALITIES)].fillna(0.0).astype(bool).all(axis=1).mean())
            if eval_mask.any()
            else None
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Valutazione comportamentale cross-modale")
    out_dir = dirs["out"]
    dataset_path = dirs["dataset_path"]
    dataset_name = str(dirs["dataset_name"])

    prereq_script = "09_build_synthetic_dataset.py" if dataset_name == "synthetic" else "01_build_dataset.py"
    require_files([dataset_path], prereq_script, check_synthetic_media=(dataset_name == "synthetic"))
    out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(dataset_path)
    if dirs.get("max_pairs") is not None:
        data = data.head(int(dirs["max_pairs"])).copy()
    if data.empty or not data["event_id"].is_unique:
        raise ValueError("Il dataset deve contenere coppie non vuote con event_id univoci.")

    has_cuda = torch.cuda.is_available()
    expected_dtype = "bfloat16" if has_cuda else "float32"

    config = {
        "model": spec.path.name,
        "model_key": spec.key,
        "family": spec.family,
        "architecture": spec.architecture,
        "encoder_type": spec.encoder_type,
        "is_moe": spec.is_moe,
        "total_params_b": spec.total_params_b,
        "active_params_b": spec.active_params_b,
        "dtype": expected_dtype,
        "seed": SEED,
        "prompt": PROMPT,
        "video": VIDEO_PARAMS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "enable_thinking": spec.enable_thinking,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "dataset_name": dataset_name,
        "max_pairs": dirs.get("max_pairs"),
        "dataset_path": str(dataset_path.relative_to(ROOT).as_posix()),
        "dataset_sha256": file_sha256(dataset_path),
    }
    config_path = out_dir / "config.json"
    log_path = out_dir / "predictions.jsonl"

    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        for k in ("model", "prompt", "video", "max_new_tokens", "do_sample", "enable_thinking", "dataset_sha256", "max_pairs"):
            if k in saved and saved.get(k) != config.get(k):
                raise ValueError(f"Configurazione diversa su '{k}': archivia {out_dir} prima di un nuovo run.")

    results = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if log_path.exists()
        else []
    )
    done = {(r["event_id"], r["modality"]) for r in results}
    jobs = [
        (row, m)
        for row in data.itertuples(index=False)
        for m in MODALITIES
        if (row.event_id, m) not in done
    ]

    if jobs:
        model, processor, device, dtype = load_model_and_processor(spec)
        runtime_meta = get_runtime_metadata(model, spec, dtype)
        config["dtype"] = runtime_meta["actual_dtype"]
        config["runtime_metadata"] = runtime_meta
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        with log_path.open("a", encoding="utf-8") as f:
            for row, modality in tqdm(jobs, desc=spec.path.name, unit="input"):
                path = ROOT / getattr(row, f"{modality}_path")
                target = int(row.numerosity)
                sync_device(device)
                start = perf_counter()

                try:
                    answer = generate_response(model, processor, path, modality, spec, device, dtype)
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:
                    sync_device(device)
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
                        "seconds": round(perf_counter() - start, 3),
                    }
                else:
                    sync_device(device)
                    pred = int(answer) if re.fullmatch(r"[0-9]+", answer) else None
                    result = {
                        "event_id": row.event_id,
                        "modality": modality,
                        "path": path.relative_to(ROOT).as_posix(),
                        "numerosity": target,
                        "answer": answer,
                        "prediction": pred,
                        "correct": pred == target,
                        "error": None,
                        "seconds": round(perf_counter() - start, 3),
                    }

                f.write(json.dumps(result) + "\n")
                f.flush()
                results.append(result)
    else:
        if not config_path.exists():
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    summarize(results, data, out_dir)


if __name__ == "__main__":
    main()