import importlib
import json
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import (
    MODALITIES,
    N_BOOT,
    N_SPLITS,
    RIDGE_ALPHA_GRID,
    ROOT,
    SEED,
    extract_source_groups,
    get_prefill_length_col,
    orthonormal_span,
    parse_args,
    require_files,
    set_global_seed,
)
from modeling import require_causal_alignment, find_decoder_layers, load_model_and_processor, prepare_inputs

_probe_mod = importlib.import_module("04_linear_probe")
select_alpha_nested_cv = _probe_mod.select_alpha_nested_cv


def unit_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.full_like(v, np.nan, dtype=np.float64)


def fit_ridge_direction(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y)
    scaler: StandardScaler = reg.named_steps["standardscaler"]
    ridge: Ridge = reg.named_steps["ridge"]
    scale = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
    w_raw = ridge.coef_ / scale
    return unit_vec(w_raw)


def select_discovery_layer(
    states: dict[str, np.ndarray],
    y_train: np.ndarray,
    groups_train: pd.Series,
    alpha_grid: np.ndarray,
    tok_train: dict[str, np.ndarray] | None = None,
) -> tuple[int, float]:
    """Seleziona lo stato con massimo allineamento coseno esclusivamente sul discovery set."""
    n_states = states["audio"].shape[1]
    g_arr = groups_train.to_numpy()
    n_inner = min(4, len(np.unique(g_arr)))
    inner_splits = list(GroupKFold(n_splits=n_inner).split(np.zeros(len(y_train)), y_train, g_arr))
    best_layer = 1
    best_cos = -np.inf
    best_alpha = float(alpha_grid[len(alpha_grid) // 2])

    for l in range(1, n_states - 1):
        a_aud = select_alpha_nested_cv(states["audio"][:, l, :], y_train, g_arr, alpha_grid)
        a_vid = select_alpha_nested_cv(states["video"][:, l, :], y_train, g_arr, alpha_grid)
        cos_vals = []
        for in_tr, _ in inner_splits:
            wa = fit_ridge_direction(states["audio"][in_tr, l, :], y_train[in_tr], a_aud)
            wv = fit_ridge_direction(states["video"][in_tr, l, :], y_train[in_tr], a_vid)
            if tok_train is not None:
                for m, w, a in [("audio", wa, a_aud), ("video", wv, a_vid)]:
                    t = fit_ridge_direction(states[m][in_tr,l,:], tok_train[m][in_tr], a)
                    if np.isfinite(t).all():
                        w[:] = unit_vec(w - (w @ t)*t)
            if np.isfinite(wa).all() and np.isfinite(wv).all():
                cos_vals.append(float(np.dot(wa, wv)))
        if cos_vals:
            mean_cos = float(np.mean(cos_vals))
            if mean_cos > best_cos:
                best_cos = mean_cos
                best_layer = l
                best_alpha = float(np.sqrt(a_aud * a_vid))
    return best_layer, best_alpha


def exact_qr_orthogonal_control(u_audio: np.ndarray, u_video: np.ndarray, seed: int) -> np.ndarray:
    """Restituisce un versore casuale rigorosamente ortogonale sia a u_audio sia a u_video."""
    rng = np.random.default_rng(seed)
    Q = orthonormal_span(np.column_stack([u_audio, u_video]))
    v = rng.standard_normal(u_audio.shape[0])
    v = v - Q @ (Q.T @ v)
    u_ctrl = unit_vec(v)
    if not np.isfinite(u_ctrl).all():
        raise RuntimeError("Vettore di controllo ortogonale degenere.")
    if abs(float(u_ctrl @ u_audio)) > 1e-12 or abs(float(u_ctrl @ u_video)) > 1e-12:
        raise RuntimeError("Verifica ortogonalità QR fallita.")
    return u_ctrl


def get_digit_token_map(tokenizer: Any) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for k in range(1, 11):
        ids = tokenizer.encode(str(k), add_special_tokens=False)
        if len(ids) == 1:
            mapping[k] = int(ids[0])
    if len(mapping) < 9:
        raise RuntimeError(f"Token numerici singoli insufficienti nel tokenizer: {mapping}")
    return mapping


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
    handle = None
    if decoder_block is not None and delta_vec is not None:
        def hook_fn(_module: nn.Module, _inp: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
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

    first_logits = out.scores[0][0].float().cpu()
    keys = sorted(digit_tokens.keys())
    selected_logits = torch.tensor([first_logits[digit_tokens[k]] for k in keys], dtype=torch.float64)
    probs = torch.softmax(selected_logits, dim=0).numpy()
    prob_valid_digit = float(torch.softmax(first_logits.double(), dim=0)[[digit_tokens[k] for k in keys]].sum())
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
        "prob_valid_digit": prob_valid_digit,
        "valid_response": int(pred is not None),
    }


def cluster_shift_ci(
    groups: pd.Series,
    steered_vals: np.ndarray,
    base_vals: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    uniq, inv = np.unique(groups.to_numpy(), return_inverse=True)
    group_indices = [np.where(inv == g)[0] for g in range(len(uniq))]
    diff = steered_vals - base_vals
    obs = float(np.nanmean(diff))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([group_indices[g] for g in sampled])
        boot_means[b] = np.nanmean(diff[idx])
    return obs, float(np.nanpercentile(boot_means, 2.5)), float(np.nanpercentile(boot_means, 97.5))


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Analisi logit e Activation Steering causale out-of-fold (senza leakage)")
    hidden_dir = dirs["hidden"]
    out_dir = dirs["steering"]
    dataset_name = str(dirs["dataset_name"])

    require_files(
        [hidden_dir / "metadata.csv", hidden_dir / "audio.npy", hidden_dir / "video.npy"],
        "03_extract_hidden_states.py",
        check_synthetic_media=(dataset_name == "synthetic"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(hidden_dir / "metadata.csv")
    states = {m: np.asarray(np.load(hidden_dir / f"{m}.npy"), dtype=np.float64) for m in MODALITIES}
    _, n_states, hidden_dim = states["audio"].shape
    alpha_grid = np.unique(np.append(RIDGE_ALPHA_GRID, float(hidden_dim)))

    y = meta["numerosity"].to_numpy(dtype=np.float64)
    tok = {m: np.log1p(meta[get_prefill_length_col(meta, m)].to_numpy(float)) for m in MODALITIES}
    groups = extract_source_groups(meta)
    g_arr = groups.to_numpy()
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))

    fold_models: list[dict[str, Any]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_states = {m: states[m][train_idx] for m in MODALITIES}
        l_star, alpha_star = select_discovery_layer(train_states, y[train_idx], groups.iloc[train_idx], alpha_grid, {m:tok[m][train_idx] for m in MODALITIES})
        a_aud = select_alpha_nested_cv(states["audio"][train_idx, l_star, :], y[train_idx], g_arr[train_idx], alpha_grid)
        a_vid = select_alpha_nested_cv(states["video"][train_idx, l_star, :], y[train_idx], g_arr[train_idx], alpha_grid)

        u_audio = fit_ridge_direction(states["audio"][train_idx, l_star, :], y[train_idx], a_aud)
        u_video = fit_ridge_direction(states["video"][train_idx, l_star, :], y[train_idx], a_vid)
        if not (np.isfinite(u_audio).all() and np.isfinite(u_video).all()):
            raise RuntimeError(f"Direzione numerica degenere nel fold {fold_idx} (state {l_star}).")

        u_shared = unit_vec(u_audio + u_video)
        if not np.isfinite(u_shared).all():
            raise RuntimeError("Direzione condivisa degenere: non sostituibile con una unimodale.")

        ua_tok = fit_ridge_direction(states["audio"][train_idx, l_star, :], tok["audio"][train_idx], a_aud)
        uv_tok = fit_ridge_direction(states["video"][train_idx, l_star, :], tok["video"][train_idx], a_vid)
        u_tok = unit_vec(ua_tok + uv_tok)
        basis = [u_audio, u_video] + [v for v in (ua_tok, uv_tok) if np.isfinite(v).all()]
        Q = orthonormal_span(np.column_stack(basis))
        rv = np.random.default_rng(SEED + fold_idx).normal(size=hidden_dim)
        u_ctrl = unit_vec(rv - Q @ (Q.T @ rv))
        if not np.isfinite(u_ctrl).all():
            raise RuntimeError("Controllo ortogonale degenere")
        random = unit_vec(np.random.default_rng(SEED + 100 + fold_idx).normal(size=hidden_dim))
        directions = {"shared": u_shared, "audio": u_audio, "video": u_video, "orthogonal_ctrl": u_ctrl, "random_ctrl": random}
        if np.isfinite(u_tok).all():
            directions["token_count"] = u_tok
        step_scale = {m: {k: max(float(np.std(states[m][train_idx, l_star, :] @ u)), 1e-6) for k,u in directions.items()} for m in MODALITIES}
        fold_models.append({
            "fold": fold_idx,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "target_state": l_star,
            "alpha_selected": alpha_star,
            "directions": directions,
            "step_scale": step_scale,
        })

    model, processor, device, dtype = load_model_and_processor(spec)
    decoder_layers = find_decoder_layers(model, expected_blocks=n_states - 1)
    causal_diagnostic = require_causal_alignment(model, processor, spec, device, dtype, decoder_layers, meta.iloc[0], ROOT)
    digit_tokens = get_digit_token_map(processor.tokenizer)
    alphas = [-2.0, -1.0, 0.0, 1.0, 2.0]

    records = []
    for fm in tqdm(fold_models, desc=f"OOF Steering ({spec.key})", unit="fold"):
        l_star = fm["target_state"]
        target_block = decoder_layers[l_star - 1]
        directions = fm["directions"]
        step_scale = fm["step_scale"]

        for sample_idx in fm["test_idx"]:
            row = meta.iloc[sample_idx]
            target = int(row["numerosity"])
            sg = str(groups.iloc[sample_idx])
            for modality in MODALITIES:
                path = ROOT / row[f"{modality}_path"]
                inputs = prepare_inputs(processor, path, modality, spec, device, dtype)

                base_res = run_steered_sample(model, processor, inputs, None, None, digit_tokens)
                for dir_name in directions:
                    records.append({
                        "fold": fm["fold"],
                        "target_state": l_star,
                        "event_id": row["event_id"],
                        "source_group": sg,
                        "modality": modality,
                        "numerosity": target,
                        "direction": dir_name,
                        "alpha": 0.0,
                        **base_res,
                    })

                for dir_name, u_vec in directions.items():
                    for alpha in alphas:
                        if alpha == 0.0:
                            continue
                        delta = torch.from_numpy(alpha * step_scale[modality][dir_name] * u_vec)
                        res = run_steered_sample(model, processor, inputs, target_block, delta, digit_tokens)
                        records.append({
                            "fold": fm["fold"],
                            "target_state": l_star,
                            "event_id": row["event_id"],
                            "source_group": sg,
                            "modality": modality,
                            "numerosity": target,
                            "direction": dir_name,
                            "alpha": alpha,
                            **res,
                        })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "steering_predictions.csv", index=False)

    base_lookup = (
        df[df["alpha"] == 0.0]
        .drop_duplicates(["event_id", "modality"])
        .set_index(["event_id", "modality"])["expected_num"]
    )

    summary_rows = []
    for (mod, d_name, alpha), grp in df.groupby(["modality", "direction", "alpha"]):
        grp_sorted = grp.sort_values("event_id")
        base_aligned = base_lookup.loc[list(zip(grp_sorted["event_id"], grp_sorted["modality"]))].to_numpy()
        shift, ci_lo, ci_hi = cluster_shift_ci(
            grp_sorted["source_group"],
            grp_sorted["expected_num"].to_numpy(),
            base_aligned,
            N_BOOT,
            SEED,
        )
        base_err = base_aligned - grp_sorted["numerosity"].to_numpy()
        patched_err = grp_sorted["expected_num"].to_numpy() - grp_sorted["numerosity"].to_numpy()
        under, over = base_err < -.5, base_err > .5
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
            "mean_prob_valid_digit": float(grp["prob_valid_digit"].mean()),
            "invalid_response_rate": float(1-grp["valid_response"].mean()),
            "mean_expected_logit": float(grp["expected_num"].mean()),
            "logit_shift_vs_base": shift,
            "shift_ci_low": ci_lo,
            "shift_ci_high": ci_hi,
            "mean_generated_pred": float(valid_pred.mean()) if not valid_pred.empty else np.nan,
            "pct_pred_1_or_2": float(valid_pred.isin([1, 2]).mean() * 100.0) if not valid_pred.empty else np.nan,
            "accuracy": float((grp["prediction"] == grp["numerosity"]).mean()),
            "mae_generated": float((grp["prediction"] - grp["numerosity"]).abs().mean()),
            "mae_logit": float((grp["expected_num"] - grp["numerosity"]).abs().mean()),
            "delta_mae_underestimated": float(np.mean(np.abs(patched_err[under])-np.abs(base_err[under]))) if under.any() else np.nan,
            "delta_mae_overestimated": float(np.mean(np.abs(patched_err[over])-np.abs(base_err[over]))) if over.any() else np.nan,
            "spearman_logit": rho_logit,
            "spearman_generated": rho_gen,
        })

    summary = pd.DataFrame(summary_rows)
    for ctrl in ("orthogonal_ctrl", "random_ctrl"):
        lookup = summary[summary.direction == ctrl].set_index(["modality", "alpha"])["logit_shift_vs_base"]
        summary["specificity_vs_" + ctrl] = [r.logit_shift_vs_base - lookup.get((r.modality, r.alpha), np.nan) for r in summary.itertuples()]
    summary.to_csv(out_dir / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    styles = [
        ("shared", "-o"),
        ("audio", "--s"),
        ("video", "-.d"),
        ("orthogonal_ctrl", ":^"),
        ("random_ctrl", ":v"),
        ("token_count", ":P"),
    ]
    for ax, mod in zip(axes, MODALITIES):
        sub = summary[summary["modality"] == mod]
        for d_name, style in styles:
            d_sub = sub[sub["direction"] == d_name].sort_values("alpha")
            ax.plot(d_sub["alpha"], d_sub["logit_shift_vs_base"], style, label=d_name)
            ax.fill_between(d_sub["alpha"], d_sub["shift_ci_low"], d_sub["shift_ci_high"], alpha=0.12)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"OOF Steering causale — {mod}", xlabel="Alpha (SD)", ylabel="Shift logit vs baseline")
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "steering_effect.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": dataset_name,
                "causal_alignment": causal_diagnostic,
                "validation": "5-fold GroupKFold out-of-sample discovery/test (Nested CV Ridge)",
                "fold_target_states": [fm["target_state"] for fm in fold_models],
                "fold_step_scales": [fm["step_scale"] for fm in fold_models],
                "alphas": alphas,
                "digit_tokens": digit_tokens,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary[summary["modality"] == "video"].to_string(index=False))


if __name__ == "__main__":
    main()