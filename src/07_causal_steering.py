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
    parse_args,
    require_files,
    set_global_seed,
)
from modeling import load_model_and_processor, prepare_inputs


def unit_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.full_like(v, np.nan, dtype=np.float64)


def select_alpha_nested_cv(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, alpha_grid: np.ndarray) -> float:
    uniq_g = np.unique(groups_tr)
    n_inner = min(4, len(uniq_g))
    if n_inner < 2:
        return float(alpha_grid[len(alpha_grid) // 2])
    inner_splits = list(GroupKFold(n_splits=n_inner).split(X_tr, y_tr, groups_tr))
    mse = np.zeros(len(alpha_grid), dtype=np.float64)
    for in_tr, in_va in inner_splits:
        sc = StandardScaler().fit(X_tr[in_tr])
        Xs_tr = sc.transform(X_tr[in_tr])
        Xs_va = sc.transform(X_tr[in_va])
        ym = float(y_tr[in_tr].mean())
        yc = y_tr[in_tr] - ym
        U, s, Vt = np.linalg.svd(Xs_tr, full_matrices=False)
        uty = U.T @ yc
        va_v = Xs_va @ Vt.T
        for i, a in enumerate(alpha_grid):
            pred = ym + va_v @ ((s / (s * s + a)) * uty)
            mse[i] += float(np.mean((y_tr[in_va] - pred) ** 2))
    return float(alpha_grid[int(np.argmin(mse))])


def fit_ridge_direction(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y)
    scaler: StandardScaler = reg.named_steps["standardscaler"]
    ridge: Ridge = reg.named_steps["ridge"]
    w_raw = ridge.coef_ / scaler.scale_
    return unit_vec(w_raw)


def select_discovery_layer(
    states: dict[str, np.ndarray],
    y_train: np.ndarray,
    tok_train: dict[str, np.ndarray],
    groups_train: pd.Series,
    alpha_grid: np.ndarray,
) -> int:
    """Seleziona lo stato con massimo allineamento coseno (controllato per token count) sul discovery set."""
    n_states = states["audio"].shape[1]
    inner_splits = list(GroupKFold(n_splits=min(4, groups_train.nunique())).split(np.zeros(len(y_train)), y_train, groups_train))
    best_layer = 1
    best_cos = -np.inf

    for l in range(1, n_states):
        cos_vals = []
        for in_tr, _ in inner_splits:
            alpha_l = float(states["audio"].shape[2])
            wa = fit_ridge_direction(states["audio"][in_tr, l, :], y_train[in_tr], alpha_l)
            wv = fit_ridge_direction(states["video"][in_tr, l, :], y_train[in_tr], alpha_l)
            wa_tok = fit_ridge_direction(states["audio"][in_tr, l, :], tok_train["audio"][in_tr], alpha_l)
            wv_tok = fit_ridge_direction(states["video"][in_tr, l, :], tok_train["video"][in_tr], alpha_l)
            wa_o = unit_vec(wa - np.dot(wa, wa_tok) * wa_tok)
            wv_o = unit_vec(wv - np.dot(wv, wv_tok) * wv_tok)
            cos_vals.append(float(np.dot(wa_o, wv_o)))
        mean_cos = float(np.mean(cos_vals))
        if mean_cos > best_cos:
            best_cos = mean_cos
            best_layer = l
    return best_layer


def exact_qr_orthogonal_control(basis_vecs: list[np.ndarray], seed: int) -> np.ndarray:
    """Restituisce un versore casuale rigorosamente ortogonale allo span di basis_vecs tramite QR ridotta."""
    rng = np.random.default_rng(seed)
    mat = np.column_stack(basis_vecs)
    Q, _ = np.linalg.qr(mat, mode="reduced")
    v = rng.standard_normal(mat.shape[0])
    v = v - Q @ (Q.T @ v)
    u_ctrl = unit_vec(v)
    for b in basis_vecs:
        if abs(float(u_ctrl @ b)) > 1e-12:
            raise RuntimeError("Verifica ortogonalità QR fallita.")
    return u_ctrl


def find_decoder_layers(model: nn.Module, expected_blocks: int) -> nn.ModuleList:
    candidates = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) == expected_blocks
    ]
    if len(candidates) == 1:
        return candidates[0][1]
    for name, mod in candidates:
        if "language" in name or "model.layers" in name or name.endswith("layers"):
            return mod
    raise RuntimeError(
        f"Impossibile identificare univocamente i {expected_blocks} blocchi decoder; "
        f"trovati: {[n for n, _ in candidates]}"
    )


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
    full_probs = torch.softmax(first_logits.to(torch.float64), dim=0)
    keys = sorted(digit_tokens.keys())
    digit_probs_raw = np.array([float(full_probs[digit_tokens[k]].item()) for k in keys], dtype=np.float64)
    prob_valid_digit = float(np.sum(digit_probs_raw))

    if prob_valid_digit > 1e-12:
        cond_probs = digit_probs_raw / prob_valid_digit
    else:
        selected_logits = torch.tensor([first_logits[digit_tokens[k]] for k in keys], dtype=torch.float64)
        cond_probs = torch.softmax(selected_logits, dim=0).numpy()

    expected_num = float(np.sum(np.array(keys, dtype=np.float64) * cond_probs))
    top_logit_num = int(keys[int(np.argmax(cond_probs))])

    gen_ids = out.sequences[0, inputs.input_ids.shape[1]:]
    answer = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    pred = int(answer) if re.fullmatch(r"[0-9]+", answer) else None

    return {
        "answer": answer,
        "prediction": pred,
        "valid_response": int(pred is not None),
        "prob_valid_digit": prob_valid_digit,
        "top_logit_num": top_logit_num,
        "expected_num": expected_num,
    }


def cluster_shift_ci(
    event_ids: pd.Series,
    steered_vals: np.ndarray,
    base_vals: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    groups = event_ids.astype(str).str.replace(r"\.\d+$", "", regex=True)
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
    spec, dirs = parse_args("Activation Steering causale out-of-fold con 6 direzioni e analisi di congruenza")
    hidden_dir = dirs["hidden"]
    out_dir = dirs["steering"]
    require_files([hidden_dir / "metadata.csv", hidden_dir / "audio.npy", hidden_dir / "video.npy"], "03_extract_hidden_states.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(hidden_dir / "metadata.csv")
    states = {m: np.asarray(np.load(hidden_dir / f"{m}.npy"), dtype=np.float64) for m in MODALITIES}
    _, n_states, hidden_dim = states["audio"].shape
    alpha_grid = np.unique(np.append(RIDGE_ALPHA_GRID, float(hidden_dim)))

    y = meta["numerosity"].to_numpy(dtype=np.float64)
    tok = {m: np.log1p(meta[get_prefill_length_col(meta, m)].to_numpy(dtype=np.float64)) for m in MODALITIES}
    groups = extract_source_groups(meta)
    g_arr = groups.to_numpy()
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))

    # 1. Discovery set per ciascun fold: layer, 6 direzioni e calibrazione separata per (modalità, direzione)
    fold_models: list[dict[str, Any]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_states = {m: states[m][train_idx] for m in MODALITIES}
        tok_train = {m: tok[m][train_idx] for m in MODALITIES}
        l_star = select_discovery_layer(train_states, y[train_idx], tok_train, groups.iloc[train_idx], alpha_grid)

        a_aud = select_alpha_nested_cv(states["audio"][train_idx, l_star, :], y[train_idx], g_arr[train_idx], alpha_grid)
        a_vid = select_alpha_nested_cv(states["video"][train_idx, l_star, :], y[train_idx], g_arr[train_idx], alpha_grid)
        a_tok_a = select_alpha_nested_cv(states["audio"][train_idx, l_star, :], tok_train["audio"], g_arr[train_idx], alpha_grid)
        a_tok_v = select_alpha_nested_cv(states["video"][train_idx, l_star, :], tok_train["video"], g_arr[train_idx], alpha_grid)

        u_audio = fit_ridge_direction(states["audio"][train_idx, l_star, :], y[train_idx], a_aud)
        u_video = fit_ridge_direction(states["video"][train_idx, l_star, :], y[train_idx], a_vid)
        u_shared = unit_vec(u_audio + u_video)

        u_tok_a = fit_ridge_direction(states["audio"][train_idx, l_star, :], tok_train["audio"], a_tok_a)
        u_tok_v = fit_ridge_direction(states["video"][train_idx, l_star, :], tok_train["video"], a_tok_v)
        u_token_count = unit_vec(u_tok_a + u_tok_v)

        rng_fold = np.random.default_rng(SEED + 500 + fold_idx)
        u_random_ctrl = unit_vec(rng_fold.standard_normal(hidden_dim))
        u_orthogonal_ctrl = exact_qr_orthogonal_control([u_audio, u_video, u_token_count], SEED + fold_idx)

        directions = {
            "shared": u_shared,
            "audio": u_audio,
            "video": u_video,
            "token_count": u_token_count,
            "random_ctrl": u_random_ctrl,
            "orthogonal_ctrl": u_orthogonal_ctrl,
        }

        # Calibra l'intensità separatamente per ciascuna modalità e direzione perturbata
        step_scale: dict[str, dict[str, float]] = {m: {} for m in MODALITIES}
        for m in MODALITIES:
            X_tr_l = states[m][train_idx, l_star, :]
            for d_name, u_vec in directions.items():
                sd_proj = float(np.std(X_tr_l @ u_vec))
                step_scale[m][d_name] = sd_proj if sd_proj > 1e-8 else 1.0

        fold_models.append({
            "fold": fold_idx,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "target_state": l_star,
            "directions": directions,
            "step_scale": step_scale,
        })

    # 2. Valutazione out-of-sample sui test fold
    model, processor, device, dtype = load_model_and_processor(spec)
    decoder_layers = find_decoder_layers(model, expected_blocks=n_states - 1)
    digit_tokens = get_digit_token_map(processor.tokenizer)
    alphas = [-2.0, -1.0, 0.0, 1.0, 2.0]

    records = []
    for fm in tqdm(fold_models, desc=f"OOF Steering 6-dir ({spec.key})", unit="fold"):
        l_star = fm["target_state"]
        target_block = decoder_layers[l_star - 1]
        directions = fm["directions"]
        step_scale = fm["step_scale"]

        for sample_idx in fm["test_idx"]:
            row = meta.iloc[sample_idx]
            target = int(row["numerosity"])
            for modality in MODALITIES:
                path = ROOT / row[f"{modality}_path"]
                inputs = prepare_inputs(processor, path, modality, spec, device, dtype)

                base_res = run_steered_sample(model, processor, inputs, None, None, digit_tokens)
                for dir_name in directions:
                    records.append({
                        "fold": fm["fold"],
                        "target_state": l_star,
                        "event_id": row["event_id"],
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
                            "modality": modality,
                            "numerosity": target,
                            "direction": dir_name,
                            "alpha": alpha,
                            **res,
                        })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "steering_predictions.csv", index=False)

    base_df = (
        df[df["alpha"] == 0.0]
        .drop_duplicates(["event_id", "modality"])
        .set_index(["event_id", "modality"])
    )
    base_lookup = base_df["expected_num"]
    base_err_lookup = base_df["expected_num"] - base_df["numerosity"]

    summary_rows = []
    for (mod, d_name, alpha), grp in df.groupby(["modality", "direction", "alpha"]):
        grp_sorted = grp.sort_values("event_id")
        pair_keys = list(zip(grp_sorted["event_id"], grp_sorted["modality"]))
        base_aligned = base_lookup.loc[pair_keys].to_numpy()
        base_err = base_err_lookup.loc[pair_keys].to_numpy()

        shift, ci_lo, ci_hi = cluster_shift_ci(
            grp_sorted["event_id"],
            grp_sorted["expected_num"].to_numpy(),
            base_aligned,
            N_BOOT,
            SEED,
        )

        # Congruenza rispetto all'errore baseline (stimoli sottostimati vs sovrastimati)
        under_mask = base_err < -0.5
        over_mask = base_err > 0.5
        mae_base_under = float(np.mean(np.abs(base_err[under_mask]))) if np.any(under_mask) else np.nan
        mae_steer_under = float(np.mean(np.abs(grp_sorted["expected_num"].to_numpy()[under_mask] - grp_sorted["numerosity"].to_numpy()[under_mask]))) if np.any(under_mask) else np.nan
        mae_base_over = float(np.mean(np.abs(base_err[over_mask]))) if np.any(over_mask) else np.nan
        mae_steer_over = float(np.mean(np.abs(grp_sorted["expected_num"].to_numpy()[over_mask] - grp_sorted["numerosity"].to_numpy()[over_mask]))) if np.any(over_mask) else np.nan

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
            "logit_shift_vs_base": shift,
            "shift_ci_low": ci_lo,
            "shift_ci_high": ci_hi,
            "mean_prob_valid_digit": float(grp["prob_valid_digit"].mean()),
            "invalid_response_rate": float(1.0 - grp["valid_response"].mean()),
            "mean_generated_pred": float(valid_pred.mean()) if not valid_pred.empty else np.nan,
            "accuracy": float((grp["prediction"] == grp["numerosity"]).mean()),
            "mae_generated": float((grp["prediction"] - grp["numerosity"]).abs().mean()),
            "mae_logit": float((grp["expected_num"] - grp["numerosity"]).abs().mean()),
            "spearman_logit": rho_logit,
            "spearman_generated": rho_gen,
            "delta_mae_underestimated": mae_steer_under - mae_base_under,
            "delta_mae_overestimated": mae_steer_over - mae_base_over,
        })

    summary = pd.DataFrame(summary_rows)

    # Aggiunge specificità rispetto a orthogonal_ctrl e random_ctrl
    ctrl_orth = summary[summary["direction"] == "orthogonal_ctrl"].set_index(["modality", "alpha"])["logit_shift_vs_base"]
    ctrl_rand = summary[summary["direction"] == "random_ctrl"].set_index(["modality", "alpha"])["logit_shift_vs_base"]
    summary["specificity_vs_orthogonal"] = [
        r["logit_shift_vs_base"] - float(ctrl_orth.loc[(r["modality"], r["alpha"])])
        for _, r in summary.iterrows()
    ]
    summary["specificity_vs_random"] = [
        r["logit_shift_vs_base"] - float(ctrl_rand.loc[(r["modality"], r["alpha"])])
        for _, r in summary.iterrows()
    ]
    summary.to_csv(out_dir / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=200)
    styles = [
        ("shared", "-o"),
        ("audio", "--s"),
        ("video", "-.d"),
        ("token_count", ":P"),
        ("orthogonal_ctrl", ":^"),
        ("random_ctrl", ":v"),
    ]
    for ax, mod in zip(axes, MODALITIES):
        sub = summary[summary["modality"] == mod]
        for d_name, style in styles:
            d_sub = sub[sub["direction"] == d_name].sort_values("alpha")
            ax.plot(d_sub["alpha"], d_sub["logit_shift_vs_base"], style, markersize=4, label=d_name)
            ax.fill_between(d_sub["alpha"], d_sub["shift_ci_low"], d_sub["shift_ci_high"], alpha=0.10)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"OOF Steering causale 6 direzioni — {mod}", xlabel="Alpha (SD specifica)", ylabel="Shift logit vs baseline")
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "steering_effect.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "validation": "5-fold GroupKFold out-of-sample discovery/test",
                "directions": ["shared", "audio", "video", "token_count", "random_ctrl", "orthogonal_ctrl"],
                "calibration": "Separate per-(modality, direction) training projection SD",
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