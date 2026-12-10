import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from tqdm import tqdm

from config import MODALITIES, ROOT, SEED, parse_args
from modeling import load_model_and_processor, prepare_inputs


def find_decoder_layers(model: nn.Module, expected_blocks: int) -> nn.ModuleList:
    """Individua automaticamente la ModuleList dei blocchi Transformer del decoder."""
    candidates = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) == expected_blocks
    ]
    if len(candidates) == 1:
        return candidates[0][1]
    # Preferisci il modulo del language model se presente più di una ModuleList della stessa lunghezza
    for name, mod in candidates:
        if "language" in name or "model.layers" in name or name.endswith("layers"):
            return mod
    raise RuntimeError(
        f"Impossibile identificare univocamente i {expected_blocks} blocchi decoder; "
        f"candidati trovati: {[n for n, _ in candidates]}"
    )


def get_digit_token_map(tokenizer: Any) -> dict[int, int]:
    """Mappa gli interi 1..10 agli ID dei rispettivi token singoli nel vocabolario."""
    mapping: dict[int, int] = {}
    for k in range(1, 11):
        ids = tokenizer.encode(str(k), add_special_tokens=False)
        if len(ids) == 1:
            mapping[k] = int(ids[0])
    if len(mapping) < 9:
        raise RuntimeError(f"Token numerici singoli insufficienti nel tokenizer: {mapping}")
    return mapping


def orthogonal_control_dir(u_audio: np.ndarray, u_video: np.ndarray, seed: int) -> np.ndarray:
    """Genera un versore casuale ortogonale sia a u_audio sia a u_video."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(u_audio.shape[0])
    for u in (u_audio, u_video):
        u_norm = u / np.linalg.norm(u)
        v = v - np.dot(v, u_norm) * u_norm
    return v / np.linalg.norm(v)


@torch.inference_mode()
def run_steered_sample(
    model: Any,
    processor: Any,
    inputs: Any,
    decoder_block: nn.Module | None,
    delta_vec: torch.Tensor | None,
    digit_tokens: dict[int, int],
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Esegue un forward pass con eventuale steering sull'ultimo token di prefill."""
    handle = None
    if decoder_block is not None and delta_vec is not None:
        def hook_fn(_module: nn.Module, _inp: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            # Applica la perturbazione solo durante il prefill (seq_len > 1) all'ultima posizione
            if hidden.ndim == 3 and hidden.shape[1] > 1:
                steered = hidden.clone()
                steered[:, -1, :] = steered[:, -1, :] + delta_vec.to(device=steered.device, dtype=steered.dtype)
                return (steered, *output[1:]) if isinstance(output, tuple) else steered
            return output

        handle = decoder_block.register_forward_hook(hook_fn)

    try:
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    finally:
        if handle is not None:
            handle.remove()

    # Logit del primo token generato ristretti ai token numerici 1..10
    first_logits = out.scores[0][0].float().cpu()
    keys = sorted(digit_tokens.keys())
    selected_logits = torch.tensor([first_logits[digit_tokens[k]] for k in keys], dtype=torch.float64)
    probs = torch.softmax(selected_logits, dim=0).numpy()
    expected_num = float(np.sum(np.array(keys, dtype=np.float64) * probs))
    top_logit_num = int(keys[int(np.argmax(probs))])

    gen_ids = out.sequences[0, inputs.input_ids.shape[1]:]
    answer = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    pred = int(answer) if re.fullmatch(r"[0-9]+", answer) else None

    return {
        "answer": answer,
        "prediction": pred,
        "top_logit_num": top_logit_num,
        "expected_num": expected_num,
    }


def main() -> None:
    spec, dirs = parse_args("Analisi logit e Activation Steering causale")
    hidden_dir, align_dir = dirs["hidden"], dirs["alignment"]
    out_dir = dirs["out"] / "causal_steering"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(hidden_dir / "metadata.csv")
    align_df = pd.read_csv(align_dir / "metrics.csv")
    weights = np.load(align_dir / "weights.npz")

    # Seleziona automaticamente lo stato con massimo allineamento direzionale (escludendo layer 0)
    valid_align = align_df[align_df["layer"] >= 1]
    target_state = int(valid_align.loc[valid_align["cos_raw"].idxmax(), "layer"])
    n_states = int(align_df["layer"].max()) + 1

    u_audio = weights["audio_dir"][target_state]
    u_video = weights["video_dir"][target_state]
    u_shared = weights["shared_dir"][target_state]
    u_ctrl = orthogonal_control_dir(u_audio, u_video, SEED)

    # Calcola la deviazione standard delle proiezioni sullo stato target per scalare alpha
    states_v = np.load(hidden_dir / "video.npy", mmap_mode="r")[:, target_state, :].astype(np.float64)
    states_a = np.load(hidden_dir / "audio.npy", mmap_mode="r")[:, target_state, :].astype(np.float64)
    step_scale = {
        "video": float(np.std(states_v @ u_shared)),
        "audio": float(np.std(states_a @ u_shared)),
    }

    directions = {
        "shared": u_shared,
        "audio": u_audio,
        "orthogonal_ctrl": u_ctrl,
    }
    alphas = [-2.0, -1.0, 0.0, 1.0, 2.0]

    model, processor, device, dtype = load_model_and_processor(spec)
    decoder_layers = find_decoder_layers(model, expected_blocks=n_states - 1)
    target_block = decoder_layers[target_state - 1]
    digit_tokens = get_digit_token_map(processor.tokenizer)

    records = []
    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc=f"Steering L{target_state} ({spec.key})"):
        target = int(row.numerosity)
        for modality in MODALITIES:
            path = ROOT / getattr(row, f"{modality}_path")
            inputs = prepare_inputs(processor, path, modality, spec, device, dtype)

            # Baseline (alpha = 0.0, eseguita una sola volta per stimolo e modalità)
            base_res = run_steered_sample(model, processor, inputs, None, None, digit_tokens)
            for dir_name in directions:
                records.append({
                    "event_id": row.event_id,
                    "modality": modality,
                    "numerosity": target,
                    "direction": dir_name,
                    "alpha": 0.0,
                    **base_res,
                })

            # Interventi per alpha != 0
            for dir_name, u_vec in directions.items():
                for alpha in alphas:
                    if alpha == 0.0:
                        continue
                    delta = torch.from_numpy(alpha * step_scale[modality] * u_vec)
                    res = run_steered_sample(model, processor, inputs, target_block, delta, digit_tokens)
                    records.append({
                        "event_id": row.event_id,
                        "modality": modality,
                        "numerosity": target,
                        "direction": dir_name,
                        "alpha": alpha,
                        **res,
                    })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "steering_predictions.csv", index=False)

    # Riepilogo per modalità, direzione e alpha
    summary_rows = []
    for (mod, d_name, alpha), grp in df.groupby(["modality", "direction", "alpha"]):
        valid_pred = grp["prediction"].dropna()
        rho_logit = float(spearmanr(grp["numerosity"], grp["expected_num"]).statistic)
        rho_gen = (
            float(spearmanr(grp.loc[valid_pred.index, "numerosity"], valid_pred).statistic)
            if len(valid_pred) > 2 and valid_pred.nunique() > 1
            else np.nan
        )
        summary_rows.append({
            "modality": mod,
            "direction": d_name,
            "alpha": alpha,
            "mean_expected_logit": float(grp["expected_num"].mean()),
            "mean_generated_pred": float(valid_pred.mean()) if not valid_pred.empty else np.nan,
            "pct_pred_1_or_2": float(valid_pred.isin([1, 2]).mean() * 100.0) if not valid_pred.empty else np.nan,
            "accuracy": float((grp["prediction"] == grp["numerosity"]).mean()),
            "mae_generated": float((grp["prediction"] - grp["numerosity"]).abs().mean()),
            "mae_logit": float((grp["expected_num"] - grp["numerosity"]).abs().mean()),
            "spearman_logit": rho_logit,
            "spearman_generated": rho_gen,
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Grafico effetto dose-risposta sul video
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    for ax, mod in zip(axes, MODALITIES):
        sub = summary[summary["modality"] == mod]
        for d_name, style in [("shared", "-o"), ("audio", "--s"), ("orthogonal_ctrl", ":^")]:
            d_sub = sub[sub["direction"] == d_name].sort_values("alpha")
            ax.plot(d_sub["alpha"], d_sub["mean_expected_logit"], style, label=d_name)
        ax.set(title=f"Steering causale — {mod} (stato {target_state})", xlabel="Alpha (SD)", ylabel="Valore atteso logit (1–10)")
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "steering_effect.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "target_state": target_state,
                "decoder_block_index": target_state - 1,
                "alphas": alphas,
                "step_scale_sd": step_scale,
                "digit_tokens": digit_tokens,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary[summary["modality"] == "video"].to_string(index=False))


if __name__ == "__main__":
    main()