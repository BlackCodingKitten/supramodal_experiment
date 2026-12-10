import importlib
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
    N_PERM,
    N_BOOT,
    N_SPLITS,
    RIDGE_ALPHA_GRID,
    SEED,
    exact_group_permutations,
    orthonormal_span,
    extract_source_groups,
    get_prefill_length_col,
    parse_args,
    require_files,
    set_global_seed,
)

_probe_mod = importlib.import_module("04_linear_probe")
select_alpha_nested_cv = _probe_mod.select_alpha_nested_cv

EXTRINSIC_CONFOUNDS = {
    "audio": ["audio_duration_s", "audio_log_rms", "audio_env_std", "audio_onset_rate"],
    "video": ["video_duration_s", "video_motion_mean", "video_motion_std", "video_motion_peak_rate"],
}
OPTIONAL_RHYTHM_COLS = ["rhythmic_regularity", "ioi_cv"]


def load_raw_confound_matrices(meta: pd.DataFrame, confounds_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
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
                    vals = np.where(np.isfinite(vals), np.log1p(np.maximum(vals, 0.0)), np.nan)
                cols.append(vals)
            for opt in OPTIONAL_RHYTHM_COLS:
                if opt in merged.columns:
                    cols.append(merged[opt].to_numpy(dtype=np.float64))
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


def haufe_activation_pattern(X_tr: np.ndarray, w_raw: np.ndarray) -> np.ndarray:
    """Trasformazione di Haufe et al. (2014): a = Cov(X_tr) @ w_raw."""
    if not np.isfinite(w_raw).all():
        return np.full_like(w_raw, np.nan)
    Xc = X_tr - X_tr.mean(axis=0, keepdims=True)
    denom = max(len(Xc) - 1, 1)
    a = (Xc.T @ (Xc @ w_raw)) / float(denom)
    return unit_vec(a)


def precompute_projectors_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups_arr: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    alpha_grid: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    max_tr = max(len(tr) for tr, _ in splits)
    P_raw = np.zeros((len(splits), X.shape[1], max_tr), dtype=np.float64)
    chosen_alphas: list[float] = []
    for f, (train_idx, _) in enumerate(splits):
        n_tr = len(train_idx)
        alpha_opt = float(X.shape[1])  # label-independent for exact permutation
        chosen_alphas.append(alpha_opt)
        scaler = StandardScaler().fit(X[train_idx])
        Xs = scaler.transform(X[train_idx])
        K = Xs @ Xs.T + alpha_opt * np.eye(n_tr, dtype=np.float64)
        P_raw[f, :, :n_tr] = np.linalg.solve(K, Xs).T / scaler.scale_[:, None]
    return P_raw, chosen_alphas


def independent_reliability(Xa, Xv, y, groups, seed=SEED, n_repeats=20):
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    unique = np.unique(g)
    def fit(X, ids):
        x = X[ids]; z = StandardScaler().fit(x); xs = z.transform(x)
        yy = y[ids] - y[ids].mean()
        w = (xs.T @ np.linalg.solve(xs @ xs.T + X.shape[1] * np.eye(len(ids)), yy)) / z.scale_
        return unit_vec(w)
    vals = []
    for _ in range(n_repeats):
        gs = rng.permutation(unique); k = len(gs)//2
        a = np.flatnonzero(np.isin(g, gs[:k])); b = np.flatnonzero(np.isin(g, gs[k:]))
        if min(len(a),len(b)) < 2: continue
        wa, wb = fit(Xa,a), fit(Xa,b); va,vb = fit(Xv,a),fit(Xv,b)
        vals.append([wa@wb, va@vb, (wa@vb+wb@va)/2])
    result = np.nanmean(vals,axis=0) if vals else [np.nan]*3
    return dict(split_half_rel_audio=result[0], split_half_rel_video=result[1], independent_split_cos=result[2])


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Allineamento direzionale pesi (Audio vs Video) con Nested CV, Haufe e FWER")
    data_dir, out_dir = dirs["hidden"], dirs["alignment"]
    confounds_path = dirs["confounds_path"]
    require_files(
        [data_dir / "metadata.csv", data_dir / "audio.npy", data_dir / "video.npy"],
        "03_extract_hidden_states.py",
    )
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
    conf_mats, confound_cols = load_raw_confound_matrices(meta, confounds_path)

    proj: dict[str, np.ndarray] = {}
    layer_alphas: dict[str, list[float]] = {m: [] for m in MODALITIES}
    for m in MODALITIES:
        p_list = []
        for l in range(n_states):
            P_l, a_list = precompute_projectors_nested_cv(
                np.asarray(states[m][:, l, :], dtype=np.float64), y, g_arr, splits, alpha_grid
            )
            p_list.append(P_l)
            layer_alphas[m].append(float(np.median(a_list)))
        proj[m] = np.stack(p_list)

    Q_ctrls: dict[tuple[str, int, int], np.ndarray] = {}
    for m in MODALITIES:
        C_mat = conf_mats[m]
        for l in range(n_states):
            for f, (train_idx, _) in enumerate(splits):
                n_tr = len(train_idx)
                C_tr = C_mat[train_idx]
                med = np.nanmedian(C_tr, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                C_imp = np.where(np.isfinite(C_tr), C_tr, med[None, :])
                Cc = C_imp - C_imp.mean(axis=0, keepdims=True)
                W_ctrl = proj[m][l, f, :, :n_tr] @ Cc
                Q = orthonormal_span(W_ctrl)
                Q_ctrls[(m, l, f)] = Q

    rows = []
    mean_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    mean_orth_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    mean_haufe_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    shared_dirs = np.full((n_states, hidden_dim), np.nan)
    shared_orth_dirs = np.full((n_states, hidden_dim), np.nan)
    shared_haufe_dirs = np.full((n_states, hidden_dim), np.nan)
    iu = np.triu_indices(N_SPLITS, k=1)

    for l in range(n_states):
        w_raw = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        w_orth = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        a_haufe = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        cos_f, cos_orth_f, cos_haufe_f, cos_haufe_orth_f = [], [], [], []
        h_orth = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}

        for f, (train_idx, _) in enumerate(splits):
            n_tr = len(train_idx)
            yc = y[train_idx] - y[train_idx].mean()
            for m in MODALITIES:
                wr = proj[m][l, f, :, :n_tr] @ yc
                wo = orthogonalize_subspace_vec(wr, Q_ctrls[(m, l, f)])
                ah = haufe_activation_pattern(np.asarray(states[m][train_idx, l, :], dtype=np.float64), wr)
                w_raw[m][f] = unit_vec(wr)
                w_orth[m][f] = unit_vec(wo)
                a_haufe[m][f] = ah
                Xtr = np.asarray(states[m][train_idx,l,:], float)
                Xc = Xtr - Xtr.mean(axis=0)
                Qh = orthonormal_span(Xc.T @ (Xc @ Q_ctrls[(m,l,f)]))
                h_orth[m][f] = unit_vec(orthogonalize_subspace_vec(ah,Qh))
            cos_f.append(float(np.dot(w_raw["audio"][f], w_raw["video"][f])))
            cos_orth_f.append(float(np.dot(w_orth["audio"][f], w_orth["video"][f])))
            cos_haufe_f.append(float(np.dot(a_haufe["audio"][f], a_haufe["video"][f])))
            cos_haufe_orth_f.append(float(h_orth["audio"][f] @ h_orth["video"][f]))

        stab_a = float(np.mean((w_raw["audio"] @ w_raw["audio"].T)[iu]))
        stab_v = float(np.mean((w_raw["video"] @ w_raw["video"].T)[iu]))
        ceiling = float(np.sqrt(max(stab_a, 0.0) * max(stab_v, 0.0)))

        stab_a_orth = float(np.mean((w_orth["audio"] @ w_orth["audio"].T)[iu]))
        stab_v_orth = float(np.mean((w_orth["video"] @ w_orth["video"].T)[iu]))
        ceiling_orth = float(np.sqrt(max(stab_a_orth, 0.0) * max(stab_v_orth, 0.0)))

        for m in MODALITIES:
            mean_dirs[m][l] = unit_vec(np.nanmean(w_raw[m], axis=0))
            mean_orth_dirs[m][l] = unit_vec(np.nanmean(w_orth[m], axis=0))
            mean_haufe_dirs[m][l] = unit_vec(np.nanmean(a_haufe[m], axis=0))
        shared_dirs[l] = unit_vec(mean_dirs["audio"][l] + mean_dirs["video"][l])
        shared_orth_dirs[l] = unit_vec(mean_orth_dirs["audio"][l] + mean_orth_dirs["video"][l])
        shared_haufe_dirs[l] = unit_vec(mean_haufe_dirs["audio"][l] + mean_haufe_dirs["video"][l])

        rows.append({
            "layer": l,
            "selected_alpha_audio": layer_alphas["audio"][l],
            "selected_alpha_video": layer_alphas["video"][l],
            "cos_raw": float(np.mean(cos_f)),
            "cos_raw_orth_confounds": float(np.mean(cos_orth_f)),
            "cos_haufe_pattern": float(np.mean(cos_haufe_f)),
            "cos_haufe_orth_confounds": float(np.mean(cos_haufe_orth_f)),
            **independent_reliability(np.asarray(states["audio"][:,l,:],float), np.asarray(states["video"][:,l,:],float), y, groups),
            "stability_audio": stab_a,
            "stability_video": stab_v,
            "overlap_fold_stability_bound": ceiling,
            "overlap_fold_stability_bound_orth": ceiling_orth,
        })

    results = pd.DataFrame(rows)
    y_perms = exact_group_permutations(groups, y, N_PERM, SEED)
    null_cos = np.zeros((n_states, N_PERM), dtype=np.float64)

    with threadpool_limits(limits=2):
        for l in tqdm(range(n_states), desc=f"Alignment FWER ({spec.key})", unit="state"):
            for f, (train_idx, _) in enumerate(splits):
                n_tr = len(train_idx)
                yc_p = y_perms[train_idx] - y_perms[train_idx].mean(axis=0, keepdims=True)
                Wa_raw = proj["audio"][l, f, :, :n_tr] @ yc_p
                Wv_raw = proj["video"][l, f, :, :n_tr] @ yc_p

                Wa = normalize_cols(Wa_raw)
                Wv = normalize_cols(Wv_raw)
                null_cos[l] += np.sum(Wa * Wv, axis=0) / N_SPLITS

    valid = np.isfinite(results["cos_raw"].to_numpy())
    null_max = np.nanmax(np.abs(null_cos[valid]), axis=0) if valid.any() else np.full(N_PERM,np.nan)

    results["p_fwer"] = [
        (1.0 + np.sum(null_max >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) and np.isfinite(null_max).all() else np.nan
        for v in results["cos_raw"]
    ]
    # Orthogonalization is descriptive, not a conditional randomization test.
    results["p_orth_fwer"] = np.nan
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
    )

    plot_df = results[results["layer"] >= 1]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.plot(plot_df["layer"], plot_df["overlap_fold_stability_bound"], "--", color="#7f7f7f", label="Overlapping-fold stability (raw)")
    ax.plot(plot_df["layer"], plot_df["cos_raw"], "-o", markersize=4, label="Cosine Audio–Video (raw)")
    ax.plot(plot_df["layer"], plot_df["cos_raw_orth_confounds"], "-s", markersize=3.5, label="Cosine ortogonale a confondenti")
    sig_orth = plot_df[plot_df["p_orth_fwer"] < 0.05]
    if not sig_orth.empty:
        ax.scatter(sig_orth["layer"], sig_orth["cos_raw_orth_confounds"], color="#d62728", s=50, zorder=5, label="p_orth_FWER < 0.05")
    ax.set(title=f"Allineamento Direzionale ({spec.key})", xlabel="State index", ylabel="Cosine similarity", ylim=(-0.2, 1.0))
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "alignment.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "shape": list(shape),
                "alpha_selection": "Fixed hidden_dim (label-independent permutation)",
                "confound_columns": confound_cols,
                "permutation_scheme": "Exact source-group stratified permutation without replacement",
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    valid_rows = results.dropna(subset=["cos_raw_orth_confounds"])
    if valid_rows.empty:
        return
    best = valid_rows.loc[valid_rows["cos_raw_orth_confounds"].idxmax()]
    print(
        f"Picco stato {int(best['layer'])}: "
        f"cos_raw={best['cos_raw']:.4f} (p={best['p_fwer']:.5f}), "
        f"cos_orth={best['cos_raw_orth_confounds']:.4f} (p={best['p_orth_fwer']:.5f})"
    )


if __name__ == "__main__":
    main()