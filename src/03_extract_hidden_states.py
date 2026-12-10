import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import (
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
from modeling import (
    extract_moe_router_stats,
    find_decoder_layers,
    get_runtime_metadata,
    inspect_sequence_positions,
    load_model_and_processor,
    prepare_inputs,
    verify_hook_hidden_state_alignment,
)


def load_pairs(out_dir: Path, dataset_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(out_dir / "predictions.csv")
    df = df[df["error"].isna() & df["modality"].isin(MODALITIES)]

    pairs = df.pivot(index="event_id", columns="modality", values="path").reindex(columns=MODALITIES).dropna()
    preds = df.pivot(index="event_id", columns="modality", values="prediction").reindex(columns=MODALITIES)
    corrs = df.pivot(index="event_id", columns="modality", values="correct").reindex(columns=MODALITIES)

    labels = df.groupby("event_id")["numerosity"].agg(["first", "nunique"])
    if not labels.loc[pairs.index, "nunique"].eq(1).all():
        raise ValueError("Numerosità discordanti tra audio e video.")

    result = pd.DataFrame({
        "event_id": pairs.index,
        "audio_path": pairs["audio"].values,
        "video_path": pairs["video"].values,
        "numerosity": labels.loc[pairs.index, "first"].astype(int).values,
        "audio_prediction": preds.loc[pairs.index, "audio"].values,
        "video_prediction": preds.loc[pairs.index, "video"].values,
        "audio_correct": corrs.loc[pairs.index, "audio"].values,
        "video_correct": corrs.loc[pairs.index, "video"].values,
    })

    for src_df in ([df.drop_duplicates("event_id")] + ([pd.read_csv(dataset_path)] if dataset_path and dataset_path.exists() else [])):
        extra_cols = [c for c in METADATA_EXTRA_COLS if c in src_df.columns and c not in result.columns]
        if extra_cols:
            n_before = len(result)
            result = result.merge(
                src_df[["event_id", *extra_cols]],
                on="event_id",
                how="left",
                validate="one_to_one",
            )
            if len(result) != n_before:
                raise RuntimeError("Merge metadati ha alterato il numero di coppie in metadata.csv.")

    if "source_group" not in result.columns:
        result["source_group"] = extract_source_groups(result)
    return result


@torch.inference_mode()
def extract_prefill_positions(
    model: Any, processor: Any, path: Path, modality: str, spec: Any, device: torch.device, dtype: torch.dtype
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    inputs = prepare_inputs(processor, path, modality, spec, device, dtype)
    pos_info = inspect_sequence_positions(processor, inputs, prompt=PROMPT)

    output = model.generate(
        **inputs, max_new_tokens=1, do_sample=False, return_dict_in_generate=True, output_hidden_states=True
    )
    if not output.hidden_states or not output.hidden_states[0]:
        raise RuntimeError("Il modello non ha restituito le hidden states del prefill.")

    states = output.hidden_states[0]
    prompt_len = int(inputs.input_ids.shape[1])
    seq_len = int(states[0].shape[1])
    hidden_dim = int(states[0].shape[2])

    if seq_len < prompt_len or any(h.ndim != 3 or h.shape != (1, seq_len, hidden_dim) for h in states):
        raise RuntimeError(f"Shape inattesa delle hidden states: {[tuple(h.shape) for h in states[:2]]}")

    last_idx = seq_len - 1
    vectors_last = torch.stack([h[0, last_idx].detach().float().cpu() for h in states]).numpy()
    if not np.isfinite(vectors_last).all():
        raise ValueError(f"Attivazioni non finite: {path}")

    nan_vec = np.full_like(vectors_last, np.nan)
    raw_media_end = pos_info["media_end_idx"]
    raw_post_media = pos_info["post_media_prompt_idx"]

    if seq_len != prompt_len:
        raw_media_end = raw_post_media = None
        pos_info["media_end_idx"] = pos_info["post_media_prompt_idx"] = None
    if raw_media_end is not None and 0 <= raw_media_end <= last_idx:
        vectors_media_end = torch.stack([h[0, int(raw_media_end)].detach().float().cpu() for h in states]).numpy()
    else:
        vectors_media_end = nan_vec

    if raw_post_media is not None and 0 <= raw_post_media <= last_idx:
        vectors_post_media = torch.stack([h[0, int(raw_post_media)].detach().float().cpu() for h in states]).numpy()
    else:
        vectors_post_media = nan_vec

    pos_info["prefill_seq_len"] = seq_len
    pos_info["last_prefill_idx"] = last_idx

    multi_pos = {
        "media_end": vectors_media_end,
        "post_media_prompt": vectors_post_media,
    }
    return vectors_last, multi_pos, pos_info


def _safe_cache_name(event_id: str, signature: str = "") -> str:
    return hashlib.sha256((signature + ":" + event_id).encode("utf-8")).hexdigest()[:24]


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Estrazione layer-wise delle hidden states di prefill (con resume)")
    out_dir, save_dir = dirs["out"], dirs["hidden"]
    dataset_path = dirs["dataset_path"]
    dataset_name = str(dirs["dataset_name"])

    require_files(
        [out_dir / "predictions.csv", out_dir / "config.json"],
        "02_run_behavioral.py",
        check_synthetic_media=(dataset_name == "synthetic"),
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model") != spec.path.name or config.get("prompt") != PROMPT or config.get("video") != VIDEO_PARAMS:
        raise ValueError("Configurazione incoerente con lo step 02_run_behavioral.py.")
    if "dataset_name" in config and config["dataset_name"] != dataset_name:
        raise ValueError(f"Dataset incoerente: config={config['dataset_name']} vs CLI={dataset_name}.")
    if dataset_path.exists() and "dataset_sha256" in config:
        if file_sha256(dataset_path) != config["dataset_sha256"]:
            raise ValueError("Hash del dataset non corrisponde a config.json dello step 02.")

    pairs = load_pairs(out_dir, dataset_path=dataset_path)
    if pairs.empty:
        raise ValueError("Nessuna coppia audio-video valutabile.")

    cache_dir = save_dir / ".partial_pairs"
    cache_dir.mkdir(parents=True, exist_ok=True)

    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    missing_rows = []
    for row in pairs.itertuples(index=False):
        cfile = cache_dir / f"{_safe_cache_name(str(row.event_id), signature)}.npz"
        if not cfile.exists():
            missing_rows.append(row)

    runtime_meta: dict[str, Any] = config.get("runtime_metadata", {})
    moe_routing_summary: dict[str, Any] | None = None
    hook_alignment_diag: dict[str, Any] | None = None

    if missing_rows:
        model, processor, device, dtype = load_model_and_processor(spec)
        runtime_meta = get_runtime_metadata(model, spec, dtype)

        first_row = missing_rows[0]
        sample_inputs = prepare_inputs(processor, ROOT / first_row.audio_path, "audio", spec, device, dtype)
        if runtime_meta.get("is_moe"):
            moe_routing_summary = extract_moe_router_stats(model, sample_inputs)
        try:
            n_blocks = runtime_meta.get("num_hidden_layers")
            if n_blocks:
                dec_layers = find_decoder_layers(model, expected_blocks=int(n_blocks))
                hook_alignment_diag = verify_hook_hidden_state_alignment(model, sample_inputs, dec_layers)
        except Exception as exc:
            hook_alignment_diag = {"error": f"{type(exc).__name__}: {exc}"}

        for row in tqdm(missing_rows, desc=f"Hidden ({spec.key})", unit="pair"):
            pair_payload: dict[str, Any] = {}
            pair_meta: dict[str, Any] = {}
            for m in MODALITIES:
                vecs_last, multi_pos, pos_info = extract_prefill_positions(
                    model, processor, ROOT / getattr(row, f"{m}_path"), m, spec, device, dtype
                )
                pair_payload[f"{m}_last"] = vecs_last
                pair_payload[f"{m}_media_end"] = multi_pos["media_end"]
                pair_payload[f"{m}_post_media"] = multi_pos["post_media_prompt"]
                for k, v in pos_info.items():
                    pair_meta[f"{m}_{k}"] = int(v) if v is not None else None

            cfile = cache_dir / f"{_safe_cache_name(str(row.event_id), signature)}.npz"
            pair_payload["meta_json"] = np.array(json.dumps(pair_meta))
            np.savez(cfile, **pair_payload)

    reps_last: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    reps_media_end: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    reps_post_media: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    meta_records: list[dict[str, Any]] = []

    for row in pairs.itertuples(index=False):
        cfile = cache_dir / f"{_safe_cache_name(str(row.event_id), signature)}.npz"
        with np.load(cfile) as z:
            pmeta = json.loads(str(z["meta_json"]))
            meta_records.append(pmeta)
            for m in MODALITIES:
                v_last = z[f"{m}_last"]
                if reps_last[m] and v_last.shape != reps_last[m][0].shape:
                    raise ValueError(f"Shape incoerente tra campioni: {v_last.shape} vs {reps_last[m][0].shape}")
                reps_last[m].append(v_last)
                reps_media_end[m].append(z[f"{m}_media_end"])
                reps_post_media[m].append(z[f"{m}_post_media"])

    arrays = {m: np.stack(reps_last[m]) for m in MODALITIES}
    if arrays["audio"].shape != arrays["video"].shape:
        raise ValueError("Shape audio e video differenti.")

    meta_df = pd.DataFrame(meta_records)
    has_media_end = True
    has_post_media = True

    for m in MODALITIES:
        np.save(save_dir / f"{m}.npy", arrays[m])
        arr_me = np.stack(reps_media_end[m])
        arr_pm = np.stack(reps_post_media[m])
        has_media_end = has_media_end and bool(np.isfinite(arr_me).all())
        has_post_media = has_post_media and bool(np.isfinite(arr_pm).all())
        np.savez(
            save_dir / f"{m}_positions.npz",
            media_end=arr_me,
            post_media_prompt=arr_pm,
        )
        pairs[f"{m}_prefill_tokens"] = meta_df[f"{m}_prefill_seq_len"].values
        pairs[f"{m}_text_tokens"] = meta_df[f"{m}_text_prompt_tokens"].values
        pairs[f"{m}_media_tokens"] = meta_df[f"{m}_media_tokens_count"].values
        pairs[f"{m}_media_start_idx"] = meta_df[f"{m}_media_start_idx"].values
        pairs[f"{m}_media_end_idx"] = meta_df[f"{m}_media_end_idx"].values
        pairs[f"{m}_post_media_idx"] = meta_df[f"{m}_post_media_prompt_idx"].values
        pairs[f"{m}_tokens"] = pairs[f"{m}_prefill_tokens"]

    pairs.to_csv(save_dir / "metadata.csv", index=False)
    (save_dir / "config.json").write_text(
        json.dumps(
            {
                "pilot_config": config,
                "dataset_name": dataset_name,
                "dataset_sha256": config.get("dataset_sha256"),
                "runtime_metadata": runtime_meta,
                "moe_routing_summary": moe_routing_summary,
                "hook_alignment_diagnostic": hook_alignment_diag,
                "has_media_end_positions": has_media_end,
                "has_post_media_positions": has_post_media,
                "position": "last prefill token (primary) + media_end/post_media_prompt (auxiliary)",
                "storage_dtype": "float32",
                "actual_inference_dtype": runtime_meta.get("actual_dtype", config.get("dtype")),
                "axis_order": ["pair", "state", "hidden_dim"],
                "includes_embedding_layer": True,
                "shape": list(arrays["audio"].shape),
                "predictions_sha256": file_sha256(out_dir / "predictions.csv"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"Salvati {arrays['audio'].shape} in {save_dir}")


if __name__ == "__main__":
    main()