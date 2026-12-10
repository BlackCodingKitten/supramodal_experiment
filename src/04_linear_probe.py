import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
    MODALITIES,
    N_BOOT,
    N_PERM,
    N_SPLITS,
    RIDGE_ALPHA_GRID,
    SEED,
    exact_group_permutations,
    extract_source_groups,
    get_prefill_length_col,
    parse_args,
    require_files,
    set_global_seed,
)

EXTRINSIC_CONFOUNDS = {
    "audio": ["audio_duration_s", "audio_log_rms", "audio_env_std"],
    "video": ["video_duration_s", "video_motion_mean", "video_motion_std"],
}
OPTIONAL_RHYTHM_COLS = ["rhythmic_regularity", "ioi_cv"]


def load_raw_confound_matrices(meta: pd.DataFrame, confounds_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Carica le matrici dei confondenti SENZA imputare mediane globali (zero data leakage)."""
    merged = meta.copy()
    used_cols = ["log1p_prefill_tokens"]
    has_conf = confounds_path.exists()
    if has_conf:
        conf = pd.read_csv(confounds_path)
        merged = merged.merge(
            conf.drop(columns=["numerosity", "source_group"], errors="ignore"),
            on="event_id",
            how="left",
            validate="one_to_one",
        )
        used_cols.extend(EXTRINSIC_CONFOUNDS["audio"] + EXTRINSIC_CONFOUNDS["video"])
        for opt in OPTIONAL_RHYTHM_COLS:
            if opt in merged.columns:
                used_cols.append(opt)
    else:
        print(f"[AVVISO] {confounds_path} non trovato: controllo solo su log1p(prefill_tokens).")

    matrices: dict[str, np.ndarray] = {}
    for m in MODALITIES:
        tok_col = get_prefill_length_col(merged, m)
        cols = [np.log1p(merged[tok_col].to_numpy(dtype=np.float64))]
        if has_conf:
            for col in EXTRINSIC_CONFOUNDS[m]:
                if col not in merged.columns:
                    continue
                vals = merged[col].to_numpy(dtype=np.float64)
                if "duration" in col or "motion" in col:
                    vals = np.where(np.isfinite(vals), np.log1p(np.maximum(vals, 0.0)), np.nan)
                cols.append(vals)
            for opt in OPTIONAL_RHYTHM_COLS:
                if opt in merged.columns:
                    cols.append(merged[opt].to_numpy(dtype=np.float64))
        matrices[m] = np.column_stack(cols)
    return matrices, used_cols


def impute_and_scale_fold(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Imputa NaN con la mediana del solo training fold e poi applica StandardScaler sul training fold."""
    medians = np.nanmedian(X_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    X_tr_imp = np.where(np.isfinite(X_tr), X_tr, medians[None, :])
    X_te_imp = np.where(np.isfinite(X_te), X_te, medians[None, :])
    scaler = StandardScaler().fit(X_tr_imp)
    return scaler.transform(X_tr_imp), scaler.transform(X_te_imp)


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(y) & np.isfinite(pred)
    yv, pv = y[valid], pred[valid]
    if len(yv) < 3:
        return {"mae": np.nan, "r2": np.nan, "spearman": np.nan, "pearson": np.nan}
    rho = float(spearmanr(yv, pv).statistic) if np.ptp(pv) > 1e-12 and np.ptp(yv) > 1e-12 else np.nan
    r_p = float(pearsonr(yv, pv).statistic) if np.ptp(pv) > 1e-12 and np.ptp(yv) > 1e-12 else np.nan
    return {
        "mae": float(mean_absolute_error(yv, pv)),
        "r2": float(r2_score(yv, pv)),
        "spearman": rho,
        "pearson": r_p,
    }


def select_alpha_nested_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alpha_grid: np.ndarray = RIDGE_ALPHA_GRID,
) -> float:
    """Seleziona alpha Ridge ottimale tramite GroupKFold interno con imputazione e scaling per fold."""
    uniq_g = np.unique(groups_tr)
    n_inner = min(4, len(uniq_g))
    if n_inner < 2:
        return float(alpha_grid[len(alpha_grid) // 2])

    inner_splits = list(GroupKFold(n_splits=n_inner).split(X_tr, y_tr, groups_tr))
    mse_scores = np.zeros(len(alpha_grid), dtype=np.float64)

    for in_tr, in_va in inner_splits:
        Xs_tr, Xs_va = impute_and_scale_fold(X_tr[in_tr], X_tr[in_va])
        y_mean = float(y_tr[in_tr].mean())
        yc_tr = y_tr[in_tr] - y_mean
        y_va = y_tr[in_va]

        U, s, Vt = np.linalg.svd(Xs_tr, full_matrices=False)
        uty = U.T @ yc_tr
        va_v = Xs_va @ Vt.T

        for a_idx, alpha in enumerate(alpha_grid):
            shrink = s / (s * s + alpha)
            pred_va = y_mean + va_v @ (shrink * uty)
            mse_scores[a_idx] += float(np.mean((y_va - pred_va) ** 2))

    best_idx = int(np.argmin(mse_scores))
    return float(alpha_grid[best_idx])


def fit_ridge_hat_operator(
    Xs_tr: np.ndarray,
    Xs_te: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Restituisce l'operatore hat out-of-fold H tale che y_hat_te = y_mean + H @ (y_tr - y_mean)."""
    n_tr = Xs_tr.shape[0]
    K = Xs_tr @ Xs_tr.T + alpha * np.eye(n_tr, dtype=np.float64)
    K_inv_Xs = np.linalg.solve(K, Xs_tr)
    return Xs_te @ K_inv_Xs.T


def cluster_bootstrap_ci(
    y: np.ndarray,
    pred: np.ndarray,
    groups: pd.Series,
    n_boot: int,
    seed: int,
    ref_pred: np.ndarray | None = None,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups.to_numpy(), return_inverse=True)
    group_indices = [np.where(inv == g)[0] for g in range(len(uniq))]
    n_g = len(uniq)

    rhos = np.full(n_boot, np.nan)
    maes = np.full(n_boot, np.nan)
    r2s = np.full(n_boot, np.nan)
    delta_rhos = np.full(n_boot, np.nan)
    delta_r2s = np.full(n_boot, np.nan)

    for b in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_indices[g] for g in sampled])
        yb, pb = y[idx], pred[idx]
        maes[b] = mean_absolute_error(yb, pb)
        if np.ptp(yb) > 1e-12:
            r2_b = r2_score(yb, pb)
            r2s[b] = r2_b
            if np.ptp(pb) > 1e-12:
                rhos[b] = spearmanr(yb, pb).statistic
                if ref_pred is not None and np.ptp(ref_pred[idx]) > 1e-12:
                    delta_rhos[b] = rhos[b] - spearmanr(yb, ref_pred[idx]).statistic
                    delta_r2s[b] = r2_b - r2_score(yb, ref_pred[idx])

    out = {
        "spearman_ci_low": float(np.nanpercentile(rhos, 2.5)),
        "spearman_ci_high": float(np.nanpercentile(rhos, 97.5)),
        "mae_ci_low": float(np.nanpercentile(maes, 2.5)),
        "mae_ci_high": float(np.nanpercentile(maes, 97.5)),
        "r2_ci_low": float(np.nanpercentile(r2s, 2.5)),
        "r2_ci_high": float(np.nanpercentile(r2s, 97.5)),
    }
    if ref_pred is not None:
        obs_delta_rho = (
            float(spearmanr(y, pred).statistic - spearmanr(y, ref_pred).statistic)
            if np.ptp(pred) > 1e-12 and np.ptp(ref_pred) > 1e-12
            else np.nan
        )
        obs_delta_r2 = float(r2_score(y, pred) - r2_score(y, ref_pred))
        out["delta_spearman_vs_confounds"] = obs_delta_rho
        out["delta_ci_low"] = float(np.nanpercentile(delta_rhos, 2.5))
        out["delta_ci_high"] = float(np.nanpercentile(delta_rhos, 97.5))
        out["delta_r2_vs_confounds"] = obs_delta_r2
        out["delta_r2_ci_low"] = float(np.nanpercentile(delta_r2s, 2.5))
        out["delta_r2_ci_high"] = float(np.nanpercentile(delta_r2s, 97.5))
    else:
        out["delta_spearman_vs_confounds"] = np.nan
        out["delta_ci_low"] = np.nan
        out["delta_ci_high"] = np.nan
        out["delta_r2_vs_confounds"] = np.nan
        out["delta_r2_ci_low"] = np.nan
        out["delta_r2_ci_high"] = np.nan
    return out


def unit_cols(mat: np.ndarray) -> np.ndarray:
    ranked = rankdata(mat, axis=0)
    ranked -= ranked.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(ranked, axis=0, keepdims=True)
    return np.where(norms > 1e-12, ranked / norms, np.nan)


def evaluate_cv_scheme(
    cv_scheme: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    meta: pd.DataFrame,
    states: dict[str, np.ndarray],
    y: np.ndarray,
    groups: pd.Series,
    conf_mats: dict[str, np.ndarray],
    alpha_grid_hidden: np.ndarray,
    alpha_grid_conf: np.ndarray,
    spec_key: str,
    run_permutations: bool = True,
) -> tuple[list[dict], list[pd.DataFrame], np.ndarray]:
    n_samples, n_states, _ = states["audio"].shape
    g_arr = groups.to_numpy()
    fold_id = np.empty(n_samples, dtype=int)
    for fold, (_, test) in enumerate(splits):
        fold_id[test] = fold

    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    confound_preds: dict[str, np.ndarray] = {}
    confound_train_preds: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    confound_H_test: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    confound_H_train: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
    confound_alphas: dict[str, list[float]] = {m: [] for m in MODALITIES}

    def save(
        layer: int,
        source: str,
        target: str,
        pred: np.ndarray,
        kind: str,
        ref_pred: np.ndarray | None = None,
        selected_alpha: float = np.nan,
        target_y: np.ndarray | None = None,
    ) -> None:
        y_eval = y if target_y is None else target_y
        base_metrics = score(y_eval, pred)
        ci_metrics = cluster_bootstrap_ci(y_eval, pred, groups, N_BOOT, SEED + abs(layer) + 10, ref_pred=ref_pred)
        rows.append({
            "cv_scheme": cv_scheme,
            "layer": layer,
            "train": source,
            "test": target,
            "kind": kind,
            "selected_alpha_median": float(selected_alpha),
            **base_metrics,
            **ci_metrics,
            "p_raw": np.nan,
            "p_fwer_cond": np.nan,
            "p_fwer_global": np.nan,
            "p_increment_fwer": np.nan,
        })
        predictions.append(
            pd.DataFrame({
                "cv_scheme": cv_scheme,
                "event_id": meta.event_id,
                "fold": fold_id,
                "layer": layer,
                "train": source,
                "test": target,
                "kind": kind,
                "numerosity": y_eval,
                "prediction": pred,
            })
        )

    for name, stat in [("median", np.median), ("mean", np.mean)]:
        pred = np.empty_like(y)
        for train, test in splits:
            pred[test] = stat(y[train])
        save(-1, "none", "both", pred, name)

    for m in MODALITIES:
        tok_col = get_prefill_length_col(meta, m)
        xt = np.log1p(meta[[tok_col]].to_numpy(dtype=np.float64))
        pred_tok = np.empty_like(y)
        tok_alphas = []
        for train, test in splits:
            a_tok = select_alpha_nested_cv(xt[train], y[train], g_arr[train], alpha_grid_conf)
            tok_alphas.append(a_tok)
            Xts_tr, Xts_te = impute_and_scale_fold(xt[train], xt[test])
            H_te = fit_ridge_hat_operator(Xts_tr, Xts_te, a_tok)
            y_tr_mean = float(y[train].mean())
            pred_tok[test] = y_tr_mean + H_te @ (y[train] - y_tr_mean)
        save(-1, m, m, pred_tok, "token_count", selected_alpha=float(np.median(tok_alphas)))

    for m in MODALITIES:
        xc = conf_mats[m]
        pred_c = np.empty_like(y)
        for train, test in splits:
            a_c = select_alpha_nested_cv(xc[train], y[train], g_arr[train], alpha_grid_conf)
            confound_alphas[m].append(a_c)
            Xcs_tr, Xcs_te = impute_and_scale_fold(xc[train], xc[test])
            H_te = fit_ridge_hat_operator(Xcs_tr, Xcs_te, a_c)
            H_tr = fit_ridge_hat_operator(Xcs_tr, Xcs_tr, a_c)
            y_tr_mean = float(y[train].mean())
            yc_tr = y[train] - y_tr_mean
            pred_c[test] = y_tr_mean + H_te @ yc_tr
            confound_train_preds[m].append(y_tr_mean + H_tr @ yc_tr)
            confound_H_test[m].append(H_te)
            confound_H_train[m].append(H_tr)
        confound_preds[m] = pred_c
        save(-1, m, m, pred_c, "confounds", selected_alpha=float(np.median(confound_alphas[m])))

    if run_permutations:
        y_perms = exact_group_permutations(groups, y, N_PERM, SEED)
        U_y_perms = unit_cols(y_perms)
        null_rhos = {
            (src, tgt): np.full((n_states, N_PERM), np.nan, dtype=np.float64)
            for src in MODALITIES
            for tgt in MODALITIES
        }
        null_delta_r2 = {m: np.full((n_states, N_PERM), np.nan, dtype=np.float64) for m in MODALITIES}
        conf_perm_oof: dict[str, np.ndarray] = {m: np.empty((n_samples, N_PERM), dtype=np.float64) for m in MODALITIES}
        conf_perm_res_tr: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
        for m in MODALITIES:
            for f_idx, (train, test) in enumerate(splits):
                yp_tr_mean = y_perms[train].mean(axis=0, keepdims=True)
                ycp_tr = y_perms[train] - yp_tr_mean
                conf_perm_oof[m][test] = yp_tr_mean + confound_H_test[m][f_idx] @ ycp_tr
                yhat_tr_perm = yp_tr_mean + confound_H_train[m][f_idx] @ ycp_tr
                conf_perm_res_tr[m].append(y_perms[train] - yhat_tr_perm)
        conf_perm_r2 = {
            m: np.array([r2_score(y_perms[:, b], conf_perm_oof[m][:, b]) for b in range(N_PERM)], dtype=np.float64)
            for m in MODALITIES
        }

    for layer in tqdm(range(n_states), desc=f"Probe [{cv_scheme}] ({spec_key})", unit="state"):
        x = {m: np.asarray(states[m][:, layer, :], dtype=np.float64) for m in MODALITIES}
        pred_oof = {(src, tgt): np.empty_like(y) for src in MODALITIES for tgt in MODALITIES}
        pred_oof_tgt_z = {(src, tgt): np.empty_like(y) for src in MODALITIES for tgt in MODALITIES if src != tgt}
        pred_resid_oof = {(src, tgt): np.empty_like(y) for src in MODALITIES for tgt in MODALITIES}
        pred_comb_oof = {m: np.empty_like(y) for m in MODALITIES}

        if run_permutations:
            pred_perm_oof = {
                (src, tgt): np.empty((n_samples, N_PERM), dtype=np.float64)
                for src in MODALITIES
                for tgt in MODALITIES
            }
            pred_comb_perm_oof = {m: np.empty((n_samples, N_PERM), dtype=np.float64) for m in MODALITIES}

        chosen_alphas: dict[str, list[float]] = {m: [] for m in MODALITIES}

        for f_idx, (train, test) in enumerate(splits):
            y_tr_mean = float(y[train].mean())
            yc_tr = y[train] - y_tr_mean
            if run_permutations:
                y_perm_mean = y_perms[train].mean(axis=0, keepdims=True)
                yc_perm = y_perms[train] - y_perm_mean

            scalers = {m: StandardScaler().fit(x[m][train]) for m in MODALITIES}
            Xs_tr = {m: scalers[m].transform(x[m][train]) for m in MODALITIES}
            Xs_te_by_src = {
                (src, tgt): scalers[src].transform(x[tgt][test])
                for src in MODALITIES
                for tgt in MODALITIES
            }
            Xs_te_own = {m: scalers[m].transform(x[m][test]) for m in MODALITIES}

            for src in MODALITIES:
                alpha_opt = select_alpha_nested_cv(x[src][train], y[train], g_arr[train], alpha_grid_hidden)
                chosen_alphas[src].append(alpha_opt)

                res_tr = y[train] - confound_train_preds[src][f_idx]
                res_tr_mean = float(res_tr.mean())
                resc_tr = res_tr - res_tr_mean

                if run_permutations:
                    res_perm_tr = conf_perm_res_tr[src][f_idx]
                    res_perm_mean = res_perm_tr.mean(axis=0, keepdims=True)
                    resc_perm_tr = res_perm_tr - res_perm_mean

                for tgt in MODALITIES:
                    H = fit_ridge_hat_operator(Xs_tr[src], Xs_te_by_src[(src, tgt)], alpha_opt)
                    pred_oof[(src, tgt)][test] = y_tr_mean + H @ yc_tr
                    pred_resid_oof[(src, tgt)][test] = res_tr_mean + H @ resc_tr

                    if run_permutations:
                        pred_perm_oof[(src, tgt)][test] = y_perm_mean + H @ yc_perm

                    if src != tgt:
                        H_tz = fit_ridge_hat_operator(Xs_tr[src], Xs_te_own[tgt], alpha_opt)
                        pred_oof_tgt_z[(src, tgt)][test] = y_tr_mean + H_tz @ yc_tr

                    if src == tgt:
                        pred_comb_oof[src][test] = confound_preds[src][test] + pred_resid_oof[(src, src)][test]
                        if run_permutations:
                            pred_comb_perm_oof[src][test] = (
                                conf_perm_oof[src][test] + res_perm_mean + H @ resc_perm_tr
                            )

        for src in MODALITIES:
            a_med = float(np.median(chosen_alphas[src]))
            for tgt in MODALITIES:
                save(layer, src, tgt, pred_oof[(src, tgt)], "hidden_state", ref_pred=confound_preds[tgt], selected_alpha=a_med)
                save(
                    layer,
                    src,
                    tgt,
                    pred_resid_oof[(src, tgt)],
                    "residualized_hidden",
                    selected_alpha=a_med,
                    target_y=y - confound_preds[tgt],
                )
                if src != tgt:
                    save(
                        layer,
                        src,
                        tgt,
                        pred_oof_tgt_z[(src, tgt)],
                        "hidden_state_tgt_zscore",
                        ref_pred=confound_preds[tgt],
                        selected_alpha=a_med,
                    )
                if run_permutations:
                    U_p = unit_cols(pred_perm_oof[(src, tgt)])
                    null_rhos[(src, tgt)][layer] = np.sum(U_y_perms * U_p, axis=0)

            save(layer, src, src, pred_comb_oof[src], "combined", ref_pred=confound_preds[src], selected_alpha=a_med)
            if run_permutations:
                comb_perm_r2 = np.array(
                    [r2_score(y_perms[:, b], pred_comb_perm_oof[src][:, b]) for b in range(N_PERM)],
                    dtype=np.float64,
                )
                null_delta_r2[src][layer] = comb_perm_r2 - conf_perm_r2[src]

    if run_permutations:
        global_null_max = np.nanmax(
            np.concatenate([np.abs(null_rhos[(s, t)]) for s in MODALITIES for t in MODALITIES], axis=0),
            axis=0,
        )
        cond_null_max = {
            (s, t): np.nanmax(np.abs(null_rhos[(s, t)]), axis=0)
            for s in MODALITIES
            for t in MODALITIES
        }
        inc_null_max = {m: np.nanmax(null_delta_r2[m], axis=0) for m in MODALITIES}

        for idx_row, r in enumerate(rows):
            if r["kind"] == "hidden_state":
                s, t, l = r["train"], r["test"], int(r["layer"])
                obs = abs(r["spearman"])
                if np.isfinite(obs):
                    rows[idx_row]["p_raw"] = (1.0 + np.sum(np.abs(null_rhos[(s, t)][l]) >= obs)) / (N_PERM + 1.0)
                    rows[idx_row]["p_fwer_cond"] = (1.0 + np.sum(cond_null_max[(s, t)] >= obs)) / (N_PERM + 1.0)
                    rows[idx_row]["p_fwer_global"] = (1.0 + np.sum(global_null_max >= obs)) / (N_PERM + 1.0)
            elif r["kind"] == "combined":
                m, l = r["train"], int(r["layer"])
                obs_dr2 = r["delta_r2_vs_confounds"]
                if np.isfinite(obs_dr2):
                    rows[idx_row]["p_raw"] = (1.0 + np.sum(null_delta_r2[m][l] >= obs_dr2)) / (N_PERM + 1.0)
                    rows[idx_row]["p_increment_fwer"] = (1.0 + np.sum(inc_null_max[m] >= obs_dr2)) / (N_PERM + 1.0)

    return rows, predictions, fold_id


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Linear probing intra/cross-modale con Nested CV, gerarchia 3 modelli e FWER")
    data_dir, out_dir = dirs["hidden"], dirs["probe"]
    confounds_path = dirs["confounds_path"]
    require_files(
        [data_dir / "metadata.csv", data_dir / "audio.npy", data_dir / "video.npy"],
        "03_extract_hidden_states.py",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape delle hidden states e metadata incompatibili.")
    if not meta.event_id.is_unique or not all(np.isfinite(x).all() for x in states.values()):
        raise ValueError("Eventi duplicati o attivazioni non finite.")

    _, _, hidden_dim = shape
    y = meta.numerosity.to_numpy(dtype=np.float64)
    groups = extract_source_groups(meta)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    conf_mats, confound_cols = load_raw_confound_matrices(meta, confounds_path)

    alpha_grid_hidden = np.unique(np.append(RIDGE_ALPHA_GRID, float(hidden_dim)))
    alpha_grid_conf = np.logspace(-3, 3, 13)

    all_rows: list[dict] = []
    all_preds: list[pd.DataFrame] = []

    with threadpool_limits(limits=2):
        rows_sg, preds_sg, fold_id = evaluate_cv_scheme(
            "source_group_kfold",
            splits,
            meta,
            states,
            y,
            groups,
            conf_mats,
            alpha_grid_hidden,
            alpha_grid_conf,
            spec.key,
            run_permutations=True,
        )
        all_rows.extend(rows_sg)
        all_preds.extend(preds_sg)
        meta.assign(source_group=groups, fold=fold_id).to_csv(out_dir / "splits.csv", index=False)

        has_family_folds = (
            "family_split_fold" in meta.columns
            and meta["family_split_fold"].notna().all()
            and meta["family_split_fold"].nunique() >= 2
        )
        if has_family_folds:
            fam_groups = meta["family_split_fold"].astype(str)
            n_fam_splits = int(fam_groups.nunique())
            fam_splits = list(GroupKFold(n_splits=n_fam_splits).split(meta, y, fam_groups))
            rows_fam, preds_fam, _ = evaluate_cv_scheme(
                "leave_one_family_out",
                fam_splits,
                meta,
                states,
                y,
                fam_groups,
                conf_mats,
                alpha_grid_hidden,
                alpha_grid_conf,
                spec.key,
                run_permutations=False,
            )
            all_rows.extend(rows_fam)
            all_preds.extend(preds_fam)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "shape": list(shape),
                "n_source_groups": int(groups.nunique()),
                "n_splits": N_SPLITS,
                "cv_schemes": sorted(metrics["cv_scheme"].unique().tolist()),
                "alpha_selection": "Nested GroupKFold CV (inner <= 4 splits) with per-fold median imputation",
                "alpha_grid_hidden": [float(a) for a in alpha_grid_hidden],
                "alpha_grid_confounds": [float(a) for a in alpha_grid_conf],
                "confound_columns": confound_cols,
                "cross_modal_transfer_modes": {
                    "hidden_state": "Strict cross-modal transfer (source scaler + source weights)",
                    "hidden_state_tgt_zscore": "Modality-calibrated transfer (target train-fold scaler + source weights)",
                },
                "n_bootstrap": N_BOOT,
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    hidden = metrics[(metrics.cv_scheme == "source_group_kfold") & (metrics.kind == "hidden_state")]
    cols_show = [
        "layer", "train", "test", "spearman", "spearman_ci_low", "spearman_ci_high",
        "delta_r2_vs_confounds", "p_fwer_global",
    ]
    print(hidden.loc[hidden.groupby(["train", "test"]).spearman.idxmax(), cols_show].to_string(index=False))


if __name__ == "__main__":
    main()