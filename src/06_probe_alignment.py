import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def load_confound_matrices(meta: pd.DataFrame, confounds_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    merged = meta.copy()
    used_cols = ["log1p_prefill_tokens"]
    has_conf = confounds_path.exists()
    if has_conf:
        conf = pd.read_csv(confounds_path)
        merged = merged.merge(conf.drop(columns=["numerosity"], errors="ignore"), on="event_id", how="left")
        used_cols.extend(EXTRINSIC_CONFOUNDS["audio"] + EXTRINSIC_CONFOUNDS["video"])
        for opt in OPTIONAL_RHYTHM_COLS:
            if opt in merged.columns:
                used_cols.append(opt)
    else:
        print(f"[AVVISO] {confounds_path} non trovato: ortogonalizzazione solo su log1p(prefill_tokens).")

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
                    vals = np.log1p(np.maximum(vals, 0.0))
                med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
                vals = np.where(np.isfinite(vals), vals, med)
                cols.append(vals)
            for opt in OPTIONAL_RHYTHM_COLS:
                if opt in merged.columns:
                    vals = merged[opt].to_numpy(dtype=np.float64)
                    med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
                    cols.append(np.where(np.isfinite(vals), vals, med))
        matrices[m] = np.column_stack(cols)
    return matrices, used_cols


def unit_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.full_like(v, np.nan, dtype=np.float64)


def normalize_cols(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    out = np.full_like(mat, np.nan, dtype=np.float64)
    ok = norms[0] > 1e-12
    out[:, ok] = mat[:, ok] / norms[:, ok]
    return out


def orthogonalize_subspace_vec(w: np.ndarray, Q_ctrl: np.ndarray) -> np.ndarray:
    if not (np.isfinite(w).all() and np.isfinite(Q_ctrl).all()):
        return np.full_like(w, np.nan)
    return w - Q_ctrl @ (Q_ctrl.T @ w)


def orthogonalize_subspace_cols(W: np.ndarray, Q_ctrl: np.ndarray) -> np.ndarray:
    return W - Q_ctrl @ (Q_ctrl.T @ W)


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


def compute_ridge_and_haufe_projectors(
    X: np.ndarray,
    y: np.ndarray,
    groups_arr: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alpha_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Precalcola sia i proiettori di decoding P_w sia i proiettori di encoding di Haufe P_a = Sigma_X @ P_w."""
    max_tr = max(len(tr) for tr, _ in splits)
    n_splits, d = len(splits), X.shape[1]
    P_w = np.zeros((n_splits, d, max_tr), dtype=np.float64)
    P_haufe = np.zeros((n_splits, d, max_tr), dtype=np.float64)
    chosen_alphas: list[float] = []

    for f, (train_idx, _) in enumerate(splits):
        n_tr = len(train_idx)
        X_tr = X[train_idx]
        alpha_opt = select_alpha_nested_cv(X_tr, y[train_idx], groups_arr[train_idx], alpha_grid)
        chosen_alphas.append(alpha_opt)

        scaler = StandardScaler().fit(X_tr)
        Xs = scaler.transform(X_tr)
        K = Xs @ Xs.T + alpha_opt * np.eye(n_tr, dtype=np.float64)
        # w_raw = (K^-1 Xs)^T / scale  -> shape (d, n_tr)
        W_op = np.linalg.solve(K, Xs).T / scaler.scale_[:, None]
        P_w[f, :, :n_tr] = W_op

        # Trasformazione di Haufe: a = Cov(X_tr) @ w = (Xc_tr^T @ (Xc_tr @ w)) / (n_tr - 1)
        Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
        denom = max(n_tr - 1, 1)
        P_haufe[f, :, :n_tr] = (Xc.T @ (Xc @ W_op)) / float(denom)

    return P_w, P_haufe, chosen_alphas


def compute_independent_split_half_ceiling(
    X_a: np.ndarray,
    X_v: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    alpha_a: float,
    alpha_v: float,
    Q_a_full: np.ndarray | None = None,
    Q_v_full: np.ndarray | None = None,
    n_splits_sh: int = 40,
    seed: int = SEED,
) -> dict[str, float]:
    """Calcola il vero noise ceiling su partizioni split-half completamente disgiunte (0% overlap)."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups.to_numpy(), return_inverse=True)
    g_members = [np.where(inv == g)[0] for g in range(len(uniq_g))]
    n_g = len(uniq_g)
    half = n_g // 2

    rel_w_a, rel_w_v, cross_w = [], [], []
    rel_h_a, rel_h_v, cross_h = [], [], []

    def fit_dir_and_haufe(X_sub: np.ndarray, y_sub: np.ndarray, alpha: float, Q_orth: np.ndarray | None):
        sc = StandardScaler().fit(X_sub)
        Xs = sc.transform(X_sub)
        yc = y_sub - y_sub.mean()
        K = Xs @ Xs.T + alpha * np.eye(len(y_sub), dtype=np.float64)
        w = (np.linalg.solve(K, Xs).T @ yc) / sc.scale_
        Xc = X_sub - X_sub.mean(axis=0, keepdims=True)
        a = (Xc.T @ (Xc @ w)) / float(max(len(y_sub) - 1, 1))
        if Q_orth is not None:
            w = orthogonalize_subspace_vec(w, Q_orth)
            a = orthogonalize_subspace_vec(a, Q_orth)
        return unit_vec(w), unit_vec(a)

    for _ in range(n_splits_sh):
        perm = rng.permutation(n_g)
        idx_A = np.concatenate([g_members[g] for g in perm[:half]])
        idx_B = np.concatenate([g_members[g] for g in perm[half : 2 * half]])

        wa_A, ha_A = fit_dir_and_haufe(X_a[idx_A], y[idx_A], alpha_a, Q_a_full)
        wa_B, ha_B = fit_dir_and_haufe(X_a[idx_B], y[idx_B], alpha_a, Q_a_full)
        wv_A, hv_A = fit_dir_and_haufe(X_v[idx_A], y[idx_A], alpha_v, Q_v_full)
        wv_B, hv_B = fit_dir_and_haufe(X_v[idx_B], y[idx_B], alpha_v, Q_v_full)

        rel_w_a.append(float(np.dot(wa_A, wa_B)))
        rel_w_v.append(float(np.dot(wv_A, wv_B)))
        cross_w.append(0.5 * (float(np.dot(wa_A, wv_B)) + float(np.dot(wa_B, wv_A))))

        rel_h_a.append(float(np.dot(ha_A, ha_B)))
        rel_h_v.append(float(np.dot(hv_A, hv_B)))
        cross_h.append(0.5 * (float(np.dot(ha_A, hv_B)) + float(np.dot(ha_B, hv_A))))

    ra_w = float(np.nanmean(rel_w_a))
    rv_w = float(np.nanmean(rel_w_v))
    ceil_w = float(np.sqrt(max(ra_w, 0.0) * max(rv_w, 0.0)))

    ra_h = float(np.nanmean(rel_h_a))
    rv_h = float(np.nanmean(rel_h_v))
    ceil_h = float(np.sqrt(max(ra_h, 0.0) * max(rv_h, 0.0)))

    return {
        "split_half_rel_audio_w": ra_w,
        "split_half_rel_video_w": rv_w,
        "noise_ceiling_w": ceil_w,
        "independent_split_cos_w": float(np.nanmean(cross_w)),
        "split_half_rel_audio_haufe": ra_h,
        "split_half_rel_video_haufe": rv_h,
        "noise_ceiling_haufe": ceil_h,
        "independent_split_cos_haufe": float(np.nanmean(cross_h)),
    }


def bootstrap_direction_alignment(
    X_a: np.ndarray,
    X_v: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    alpha_a: float,
    alpha_v: float,
    Q_a: np.ndarray,
    Q_v: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap a livello di gruppo sorgente per stimare CI al 95% dell'allineamento Audio-Video."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups.to_numpy(), return_inverse=True)
    g_members = [np.where(inv == g)[0] for g in range(len(uniq_g))]
    n_g = len(uniq_g)

    cos_w_b = np.full(n_boot, np.nan)
    cos_wo_b = np.full(n_boot, np.nan)
    cos_h_b = np.full(n_boot, np.nan)
    cos_ho_b = np.full(n_boot, np.nan)

    for b in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_members[g] for g in sampled])
        yb = y[idx]
        if np.ptp(yb) < 1e-12:
            continue
        yc = yb - yb.mean()

        dirs_w, dirs_wo, dirs_h, dirs_ho = {}, {}, {}, {}
        for m, X_m, alpha_m, Q_m in [("audio", X_a, alpha_a, Q_a), ("video", X_v, alpha_v, Q_v)]:
            Xm = X_m[idx]
            sc = StandardScaler().fit(Xm)
            Xs = sc.transform(Xm)
            K = Xs @ Xs.T + alpha_m * np.eye(len(yb), dtype=np.float64)
            w = (np.linalg.solve(K, Xs).T @ yc) / sc.scale_
            Xc = Xm - Xm.mean(axis=0, keepdims=True)
            a = (Xc.T @ (Xc @ w)) / float(max(len(yb) - 1, 1))
            dirs_w[m] = unit_vec(w)
            dirs_wo[m] = unit_vec(orthogonalize_subspace_vec(w, Q_m))
            dirs_h[m] = unit_vec(a)
            dirs_ho[m] = unit_vec(orthogonalize_subspace_vec(a, Q_m))

        cos_w_b[b] = float(np.dot(dirs_w["audio"], dirs_w["video"]))
        cos_wo_b[b] = float(np.dot(dirs_wo["audio"], dirs_wo["video"]))
        cos_h_b[b] = float(np.dot(dirs_h["audio"], dirs_h["video"]))
        cos_ho_b[b] = float(np.dot(dirs_ho["audio"], dirs_ho["video"]))

    return {
        "cos_raw_ci_low": float(np.nanpercentile(cos_w_b, 2.5)),
        "cos_raw_ci_high": float(np.nanpercentile(cos_w_b, 97.5)),
        "cos_orth_ci_low": float(np.nanpercentile(cos_wo_b, 2.5)),
        "cos_orth_ci_high": float(np.nanpercentile(cos_wo_b, 97.5)),
        "cos_haufe_ci_low": float(np.nanpercentile(cos_h_b, 2.5)),
        "cos_haufe_ci_high": float(np.nanpercentile(cos_h_b, 97.5)),
        "cos_haufe_orth_ci_low": float(np.nanpercentile(cos_ho_b, 2.5)),
        "cos_haufe_orth_ci_high": float(np.nanpercentile(cos_ho_b, 97.5)),
    }


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Allineamento direzionale (Decoding vs Haufe Encoding), Split-Half Ceiling e FWER")
    data_dir, out_dir = dirs["hidden"], dirs["alignment"]
    confounds_path = dirs["confounds_path"]
    require_files([data_dir / "metadata.csv", data_dir / "audio.npy", data_dir / "video.npy"], "03_extract_hidden_states.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    shape = states["audio"].shape
    _, n_states, hidden_dim = shape

    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = extract_source_groups(meta)
    g_arr = groups.to_numpy()
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    alpha_grid = np.unique(np.append(RIDGE_ALPHA_GRID, float(hidden_dim)))
    conf_mats, confound_cols = load_confound_matrices(meta, confounds_path)

    proj_w: dict[str, np.ndarray] = {}
    proj_haufe: dict[str, np.ndarray] = {}
    layer_alphas: dict[str, list[float]] = {m: [] for m in MODALITIES}

    with threadpool_limits(limits=2):
        for m in MODALITIES:
            pw_list, ph_list = [], []
            for l in range(n_states):
                pw, ph, a_list = compute_ridge_and_haufe_projectors(
                    np.asarray(states[m][:, l, :], dtype=np.float64), y, g_arr, splits, alpha_grid
                )
                pw_list.append(pw)
                ph_list.append(ph)
                layer_alphas[m].append(float(np.median(a_list)))
            proj_w[m] = np.stack(pw_list)
            proj_haufe[m] = np.stack(ph_list)

    # Pre-calcola basi ortonormali Q_ctrl del sottospazio dei confondenti (per decoding e Haufe)
    Q_ctrls_w: dict[tuple[str, int, int], np.ndarray] = {}
    Q_ctrls_h: dict[tuple[str, int, int], np.ndarray] = {}
    for m in MODALITIES:
        C_mat = conf_mats[m]
        for l in range(n_states):
            for f, (train_idx, _) in enumerate(splits):
                n_tr = len(train_idx)
                Cc = C_mat[train_idx] - C_mat[train_idx].mean(axis=0, keepdims=True)
                Qw, _ = np.linalg.qr(proj_w[m][l, f, :, :n_tr] @ Cc, mode="reduced")
                Qh, _ = np.linalg.qr(proj_haufe[m][l, f, :, :n_tr] @ Cc, mode="reduced")
                Q_ctrls_w[(m, l, f)] = Qw
                Q_ctrls_h[(m, l, f)] = Qh

    rows = []
    mean_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    mean_orth_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    shared_dirs = np.full((n_states, hidden_dim), np.nan)
    shared_orth_dirs = np.full((n_states, hidden_dim), np.nan)

    mean_haufe_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    mean_haufe_orth_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    shared_haufe_dirs = np.full((n_states, hidden_dim), np.nan)
    shared_haufe_orth_dirs = np.full((n_states, hidden_dim), np.nan)
    token_count_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}

    iu = np.triu_indices(N_SPLITS, k=1)

    for l in range(n_states):
        w_raw = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        w_orth = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        h_raw = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        h_orth = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        c_raw = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        tok_f = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}

        cos_w_f, cos_wo_f, cos_h_f, cos_ho_f, cos_c_f = [], [], [], [], []

        for f, (train_idx, _) in enumerate(splits):
            n_tr = len(train_idx)
            yc = y[train_idx] - y[train_idx].mean()
            high_mask = y[train_idx] > np.median(y[train_idx])

            for m in MODALITIES:
                wr = proj_w[m][l, f, :, :n_tr] @ yc
                wo = orthogonalize_subspace_vec(wr, Q_ctrls_w[(m, l, f)])
                w_raw[m][f] = unit_vec(wr)
                w_orth[m][f] = unit_vec(wo)

                hr = proj_haufe[m][l, f, :, :n_tr] @ yc
                ho = orthogonalize_subspace_vec(hr, Q_ctrls_h[(m, l, f)])
                h_raw[m][f] = unit_vec(hr)
                h_orth[m][f] = unit_vec(ho)

                # Contrasto di attivazione standardizzato (High vs Low numerosity)
                X_tr = np.asarray(states[m][train_idx, l, :], dtype=np.float64)
                if np.any(high_mask) and np.any(~high_mask):
                    contrast = X_tr[high_mask].mean(axis=0) - X_tr[~high_mask].mean(axis=0)
                else:
                    contrast = hr
                c_raw[m][f] = unit_vec(contrast)

                # Direzione token_count (prima colonna di conf_mats[m])
                tc = conf_mats[m][train_idx, 0] - conf_mats[m][train_idx, 0].mean()
                tok_f[m][f] = unit_vec(proj_w[m][l, f, :, :n_tr] @ tc)

            cos_w_f.append(float(np.dot(w_raw["audio"][f], w_raw["video"][f])))
            cos_wo_f.append(float(np.dot(w_orth["audio"][f], w_orth["video"][f])))
            cos_h_f.append(float(np.dot(h_raw["audio"][f], h_raw["video"][f])))
            cos_ho_f.append(float(np.dot(h_orth["audio"][f], h_orth["video"][f])))
            cos_c_f.append(float(np.dot(c_raw["audio"][f], c_raw["video"][f])))

        # Stabilità tra fold sovrapposti (esplicitamente distinta dal split-half noise ceiling!)
        fold_stab_a = float(np.mean((w_raw["audio"] @ w_raw["audio"].T)[iu]))
        fold_stab_v = float(np.mean((w_raw["video"] @ w_raw["video"].T)[iu]))
        fold_stab_geom = float(np.sqrt(max(fold_stab_a, 0.0) * max(fold_stab_v, 0.0)))

        fold_stab_a_orth = float(np.mean((w_orth["audio"] @ w_orth["audio"].T)[iu]))
        fold_stab_v_orth = float(np.mean((w_orth["video"] @ w_orth["video"].T)[iu]))
        fold_stab_geom_orth = float(np.sqrt(max(fold_stab_a_orth, 0.0) * max(fold_stab_v_orth, 0.0)))

        # Vero Noise Ceiling su split-half disgiunti (0% overlap)
        Qa_full, _ = np.linalg.qr(
            np.column_stack([Q_ctrls_w[("audio", l, f)] for f in range(N_SPLITS)]), mode="reduced"
        )
        Qv_full, _ = np.linalg.qr(
            np.column_stack([Q_ctrls_w[("video", l, f)] for f in range(N_SPLITS)]), mode="reduced"
        )
        Xa_l = np.asarray(states["audio"][:, l, :], dtype=np.float64)
        Xv_l = np.asarray(states["video"][:, l, :], dtype=np.float64)

        sh_raw = compute_independent_split_half_ceiling(
            Xa_l, Xv_l, y, groups, layer_alphas["audio"][l], layer_alphas["video"][l], None, None, n_splits_sh=40, seed=SEED + l
        )
        sh_orth = compute_independent_split_half_ceiling(
            Xa_l, Xv_l, y, groups, layer_alphas["audio"][l], layer_alphas["video"][l], Qa_full, Qv_full, n_splits_sh=40, seed=SEED + 1000 + l
        )

        boot_ci = bootstrap_direction_alignment(
            Xa_l, Xv_l, y, groups, layer_alphas["audio"][l], layer_alphas["video"][l], Qa_full, Qv_full, n_boot=min(N_BOOT, 500), seed=SEED + 2000 + l
        )

        for m in MODALITIES:
            mean_dirs[m][l] = unit_vec(np.nanmean(w_raw[m], axis=0))
            mean_orth_dirs[m][l] = unit_vec(np.nanmean(w_orth[m], axis=0))
            mean_haufe_dirs[m][l] = unit_vec(np.nanmean(h_raw[m], axis=0))
            mean_haufe_orth_dirs[m][l] = unit_vec(np.nanmean(h_orth[m], axis=0))
            token_count_dirs[m][l] = unit_vec(np.nanmean(tok_f[m], axis=0))

        shared_dirs[l] = unit_vec(mean_dirs["audio"][l] + mean_dirs["video"][l])
        shared_orth_dirs[l] = unit_vec(mean_orth_dirs["audio"][l] + mean_orth_dirs["video"][l])
        shared_haufe_dirs[l] = unit_vec(mean_haufe_dirs["audio"][l] + mean_haufe_dirs["video"][l])
        shared_haufe_orth_dirs[l] = unit_vec(mean_haufe_orth_dirs["audio"][l] + mean_haufe_orth_dirs["video"][l])

        rows.append({
            "layer": l,
            "cos_raw": float(np.mean(cos_w_f)),
            "cos_raw_orth_confounds": float(np.mean(cos_wo_f)),
            "cos_haufe": float(np.mean(cos_h_f)),
            "cos_haufe_orth_confounds": float(np.mean(cos_ho_f)),
            "cos_contrast": float(np.mean(cos_c_f)),
            **boot_ci,
            "fold_stability_audio": fold_stab_a,
            "fold_stability_video": fold_stab_v,
            "fold_stability_geom_mean": fold_stab_geom,
            "fold_stability_geom_mean_orth": fold_stab_geom_orth,
            "noise_ceiling": sh_raw["noise_ceiling_w"],
            "noise_ceiling_orth": sh_orth["noise_ceiling_w"],
            "noise_ceiling_haufe": sh_raw["noise_ceiling_haufe"],
            "noise_ceiling_haufe_orth": sh_orth["noise_ceiling_haufe"],
            "independent_split_cos_w": sh_raw["independent_split_cos_w"],
            "independent_split_cos_w_orth": sh_orth["independent_split_cos_w"],
            "independent_split_cos_haufe_orth": sh_orth["independent_split_cos_haufe"],
        })

    results = pd.DataFrame(rows)
    y_perms = exact_group_permutations(groups, y, N_PERM, SEED)
    null_cos_w = np.zeros((n_states, N_PERM), dtype=np.float64)
    null_cos_wo = np.zeros((n_states, N_PERM), dtype=np.float64)
    null_cos_h = np.zeros((n_states, N_PERM), dtype=np.float64)
    null_cos_ho = np.zeros((n_states, N_PERM), dtype=np.float64)

    with threadpool_limits(limits=2):
        for l in tqdm(range(n_states), desc=f"Alignment FWER ({spec.key})", unit="state"):
            for f, (train_idx, _) in enumerate(splits):
                n_tr = len(train_idx)
                yc_p = y_perms[train_idx] - y_perms[train_idx].mean(axis=0, keepdims=True)

                Wa_raw = proj_w["audio"][l, f, :, :n_tr] @ yc_p
                Wv_raw = proj_w["video"][l, f, :, :n_tr] @ yc_p
                Wa = normalize_cols(Wa_raw)
                Wv = normalize_cols(Wv_raw)
                null_cos_w[l] += np.sum(Wa * Wv, axis=0) / N_SPLITS

                Wa_o = normalize_cols(orthogonalize_subspace_cols(Wa_raw, Q_ctrls_w[("audio", l, f)]))
                Wv_o = normalize_cols(orthogonalize_subspace_cols(Wv_raw, Q_ctrls_w[("video", l, f)]))
                null_cos_wo[l] += np.sum(Wa_o * Wv_o, axis=0) / N_SPLITS

                Ha_raw = proj_haufe["audio"][l, f, :, :n_tr] @ yc_p
                Hv_raw = proj_haufe["video"][l, f, :, :n_tr] @ yc_p
                Ha = normalize_cols(Ha_raw)
                Hv = normalize_cols(Hv_raw)
                null_cos_h[l] += np.sum(Ha * Hv, axis=0) / N_SPLITS

                Ha_o = normalize_cols(orthogonalize_subspace_cols(Ha_raw, Q_ctrls_h[("audio", l, f)]))
                Hv_o = normalize_cols(orthogonalize_subspace_cols(Hv_raw, Q_ctrls_h[("video", l, f)]))
                null_cos_ho[l] += np.sum(Ha_o * Hv_o, axis=0) / N_SPLITS

    valid = np.isfinite(results["cos_raw"].to_numpy())
    null_max_w = np.nanmax(np.abs(null_cos_w[valid]), axis=0)
    null_max_wo = np.nanmax(np.abs(null_cos_wo[valid]), axis=0)
    null_max_h = np.nanmax(np.abs(null_cos_h[valid]), axis=0)
    null_max_ho = np.nanmax(np.abs(null_cos_ho[valid]), axis=0)

    results["p_fwer"] = [
        (1.0 + np.sum(null_max_w >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_raw"]
    ]
    results["p_orth_fwer"] = [
        (1.0 + np.sum(null_max_wo >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_raw_orth_confounds"]
    ]
    results["p_haufe_fwer"] = [
        (1.0 + np.sum(null_max_h >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_haufe"]
    ]
    results["p_haufe_orth_fwer"] = [
        (1.0 + np.sum(null_max_ho >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_haufe_orth_confounds"]
    ]

    results.to_csv(out_dir / "metrics.csv", index=False)
    np.savez(
        out_dir / "weights.npz",
        audio_dir=mean_dirs["audio"],
        video_dir=mean_dirs["video"],
        shared_dir=shared_dirs,
        audio_orth_dir=mean_orth_dirs["audio"],
        video_orth_dir=mean_orth_dirs["video"],
        shared_orth_dir=shared_orth_dirs,
        audio_haufe_dir=mean_haufe_dirs["audio"],
        video_haufe_dir=mean_haufe_dirs["video"],
        shared_haufe_dir=shared_haufe_dirs,
        audio_haufe_orth_dir=mean_haufe_orth_dirs["audio"],
        video_haufe_orth_dir=mean_haufe_orth_dirs["video"],
        shared_haufe_orth_dir=shared_haufe_orth_dirs,
        audio_token_count_dir=token_count_dirs["audio"],
        video_token_count_dir=token_count_dirs["video"],
    )

    plot_df = results[results["layer"] >= 1]
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=200)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.plot(plot_df["layer"], plot_df["noise_ceiling_orth"], "--", color="#7f7f7f", label="Split-half ceiling (orth)")
    ax.plot(plot_df["layer"], plot_df["cos_raw"], "-o", markersize=3.5, label="Decoding w (raw)")
    ax.plot(plot_df["layer"], plot_df["cos_raw_orth_confounds"], "-s", markersize=3.5, label="Decoding w (orth confounds)")
    ax.plot(plot_df["layer"], plot_df["cos_haufe_orth_confounds"], "-^", markersize=3.5, label="Haufe encoding a (orth)")
    sig_orth = plot_df[plot_df["p_orth_fwer"] < 0.05]
    if not sig_orth.empty:
        ax.scatter(sig_orth["layer"], sig_orth["cos_raw_orth_confounds"], color="#d62728", s=48, zorder=5, label="p_orth_FWER < 0.05")
    ax.set(title=f"Allineamento Direzionale Decoding vs Encoding ({spec.key})", xlabel="State index", ylabel="Cosine similarity", ylim=(-0.25, 1.0))
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "alignment.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "shape": list(shape),
                "alpha_selection": "Nested GroupKFold CV",
                "confound_columns": confound_cols,
                "noise_ceiling_method": "Independent 50/50 disjoint source-group split-half (0% sample overlap)",
                "permutation_scheme": "Exact source-group stratified permutation without replacement",
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    best = results.loc[results["cos_raw_orth_confounds"].idxmax()]
    print(
        f"Picco stato {int(best['layer'])}: "
        f"cos_w_orth={best['cos_raw_orth_confounds']:.4f} (p={best['p_orth_fwer']:.5f}), "
        f"cos_haufe_orth={best['cos_haufe_orth_confounds']:.4f} (p={best['p_haufe_orth_fwer']:.5f})"
    )


if __name__ == "__main__":
    main()