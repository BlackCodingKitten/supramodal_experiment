import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import MODALITIES, PROMPT, ROOT, VIDEO_PARAMS, parse_args
from modeling import load_model_and_processor, prepare_inputs


def load_pairs(out_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(out_dir / "predictions.csv")
    df = df[df["error"].isna() & df["modality"].isin(MODALITIES)]

    pairs = df.pivot(index="event_id", columns="modality", values="path").reindex(columns=MODALITIES).dropna()
    preds = df.pivot(index="event_id", columns="modality", values="prediction").reindex(columns=MODALITIES)
    corrs = df.pivot(index="event_id", columns="modality", values="correct").reindex(columns=MODALITIES)

    labels = df.groupby("event_id")["numerosity"].agg(["first", "nunique"])
    if not labels.loc[pairs.index, "nunique"].eq(1).all():
        raise ValueError("Numerosità discordanti tra audio e video.")

    return pd.DataFrame({
        "event_id": pairs.index,
        "audio_path": pairs["audio"].values,
        "video_path": pairs["video"].values,
        "numerosity": labels.loc[pairs.index, "first"].astype(int).values,
        "audio_prediction": preds.loc[pairs.index, "audio"].values,
        "video_prediction": preds.loc[pairs.index, "video"].values,
        "audio_correct": corrs.loc[pairs.index, "audio"].values,
        "video_correct": corrs.loc[pairs.index, "video"].values,
    })


@torch.inference_mode()
def extract_last_prefill(
    model: Any, processor: Any, path: Path, modality: str, spec: Any, device: torch.device, dtype: torch.dtype
) -> tuple[np.ndarray, int]:
    inputs = prepare_inputs(processor, path, modality, spec, device, dtype)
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

    vectors = torch.stack([h[0, -1] for h in states]).float().cpu().numpy()
    if not np.isfinite(vectors).all():
        raise ValueError(f"Attivazioni non finite: {path}")
    return vectors, seq_len


def main() -> None:
    spec, dirs = parse_args("Estrazione hidden states ultimo token di prefill")
    out_dir, save_dir = dirs["out"], dirs["hidden"]
    save_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model") != spec.path.name or config.get("prompt") != PROMPT or config.get("video") != VIDEO_PARAMS:
        raise ValueError("Configurazione incoerente con lo step 02_run_behavioral.py.")

    pairs = load_pairs(out_dir)
    if pairs.empty:
        raise ValueError("Nessuna coppia audio-video valutabile.")

    model, processor, device, dtype = load_model_and_processor(spec)
    reps: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    lengths: dict[str, list[int]] = {m: [] for m in MODALITIES}

    for row in tqdm(pairs.itertuples(index=False), total=len(pairs), desc=f"Hidden ({spec.key})", unit="pair"):
        for m in MODALITIES:
            vecs, seq_len = extract_last_prefill(model, processor, ROOT / getattr(row, f"{m}_path"), m, spec, device, dtype)
            if reps[m] and vecs.shape != reps[m][0].shape:
                raise ValueError(f"Shape incoerente tra campioni: {vecs.shape} vs {reps[m][0].shape}")
            reps[m].append(vecs)
            lengths[m].append(seq_len)

    arrays = {m: np.stack(reps[m]) for m in MODALITIES}
    if arrays["audio"].shape != arrays["video"].shape:
        raise ValueError("Shape audio e video differenti.")

    for m in MODALITIES:
        np.save(save_dir / f"{m}.npy", arrays[m])
        pairs[f"{m}_tokens"] = lengths[m]

    pairs.to_csv(save_dir / "metadata.csv", index=False)
    (save_dir / "config.json").write_text(
        json.dumps(
            {
                "pilot_config": config,
                "position": "last prefill token",
                "storage_dtype": "float32",
                "axis_order": ["pair", "state", "hidden_dim"],
                "includes_embedding_layer": True,
                "shape": list(arrays["audio"].shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Salvati {arrays['audio'].shape} in {save_dir}")


if __name__ == "__main__":
    main()