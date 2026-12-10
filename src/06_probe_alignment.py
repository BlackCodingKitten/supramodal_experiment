import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import CONFOUNDS_PATH, MODALITIES, N_PERM, N_SPLITS, SEED, parse_args

EXTRINSIC_CONFOUNDS = {
    "audio": ["audio_duration_s", "audio_log_rms", "audio_env_std"],
    "video": ["video_duration_s", "video_motion_mean", "video_motion_std"],
}


def load_confound_matrices(meta: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[str]]:
    merged = meta.copy()
    used_cols = ["log1p_tokens"]
    if CONFOUNDS_PATH.exists():
        conf = pd.read_csv(CONFOUNDS_PATH)
        merged = merged.merge(conf.drop(columns=["numerosity"], errors="ignore"), on="event_id", how="left")
        used_cols.extend(EXTRINSIC_CONFOUNDS["audio"] + EXTRINSIC_CONFOUNDS["video"])
    else:
        print(f"[AVVISO] {CONFOUNDS_PATH} non trovato: ortogonalizzazione solo su log1p(tokens).")

    matrices: dict[str, np.ndarray] = {}
    for m in MODALITIES:
        cols = [np.log1p(merged[f"{m}_tokens"].to_numpy(dtype=np.float64))]
        if CONFOUNDS_PATH.exists():
            for col in EXTRINSIC_CONFOUNDS[m]:
                vals = merged[col].to_numpy(dtype=np.float64)
                if "duration" in col or "motion" in col:
                    vals = np.log1p(np.maximum(vals, 0.0))
                vals = np.where(np.isfinite(vals), vals, np.nanmedian(vals))
                cols.append(vals)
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


def precompute_projectors(X: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]], alpha: float) -> np.ndarray:
    max_tr = max(len(tr) for tr, _ in splits)
    P_raw = np.zeros((len(splits), X.shape[1], max_tr), dtype=np.float64)
    for f, (train_idx, _) in enumerate(splits):
        n_tr = len(train_idx)
        scaler = StandardScaler().fit(X[train_idx])
        Xs = scaler.transform(X[train_idx])
        K = Xs @ Xs.T + alpha * np.eye(n_tr, dtype=np.float64)
        P_raw[f, :, :n_tr] = np.linalg.solve(K, Xs).T / scaler.scale_[:, None]
    return P_raw


def group_permutations(groups: pd.Series, y: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups.to_numpy(), return_inverse=True)
    group_indices = [np.where(inv == g)[0] for g in range(len(uniq))]
    perms = np.empty((len(y), n_perm), dtype=np.float64)
    for b in range(n_perm):
        order = rng.permutation(len(uniq))
        yp = np.empty_like(y)
        for dst, src in enumerate(order):
            d_idx, s_idx = group_indices[dst], group_indices[src]
            yp[d_idx] = y[s_idx] if len(d_idx) == len(s_idx) else rng.choice(y[s_idx], size=len(d_idx), replace=True)
        perms[:, b] = yp
    return perms


def main() -> None:
    spec, dirs = parse_args("Allineamento direzionale pesi (Audio vs Video) con ortogonalizzazione completa e FWER")
    data_dir, out_dir = dirs["hidden"], dirs["alignment"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    shape = states["audio"].shape
    _, n_states, hidden_dim = shape

    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = meta["event_id"].str.replace(r"\.\d+$", "", regex=True)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    alpha = float(hidden_dim)
    conf_mats, confound_cols = load_confound_matrices(meta)

    proj = {
        m: np.stack([precompute_projectors(np.asarray(states[m][:, l, :], dtype=np.float64), splits, alpha) for l in range(n_states)])
        for m in MODALITIES
    }

    # Pre-calcola per ogni (modalità, layer, fold) la base ortonormale Q_ctrl del sottospazio confondenti
    Q_ctrls: dict[tuple[str, int, int], np.ndarray] = {}
    for m in MODALITIES:
        C_mat = conf_mats[m]  # (N, n_conf)
        for l in range(n_states):
            for f, (train_idx, _) in enumerate(splits):
                n_tr = len(train_idx)
                Cc = C_mat[train_idx] - C_mat[train_idx].mean(axis=0, keepdims=True)
                W_ctrl = proj[m][l, f, :, :n_tr] @ Cc  # (hidden_dim, n_conf)
                Q, _ = np.linalg.qr(W_ctrl, mode="reduced")
                Q_ctrls[(m, l, f)] = Q

    rows = []
    mean_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    mean_orth_dirs = {m: np.full((n_states, hidden_dim), np.nan) for m in MODALITIES}
    shared_dirs = np.full((n_states, hidden_dim), np.nan)
    shared_orth_dirs = np.full((n_states, hidden_dim), np.nan)
    iu = np.triu_indices(N_SPLITS, k=1)

    for l in range(n_states):
        w_raw = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        w_orth = {m: np.zeros((N_SPLITS, hidden_dim)) for m in MODALITIES}
        cos_f, cos_orth_f = [], []

        for f, (train_idx, _) in enumerate(splits):
            n_tr = len(train_idx)
            yc = y[train_idx] - y[train_idx].mean()
            for m in MODALITIES:
                wr = proj[m][l, f, :, :n_tr] @ yc
                wo = orthogonalize_subspace_vec(wr, Q_ctrls[(m, l, f)])
                w_raw[m][f] = unit_vec(wr)
                w_orth[m][f] = unit_vec(wo)
            cos_f.append(float(np.dot(w_raw["audio"][f], w_raw["video"][f])))
            cos_orth_f.append(float(np.dot(w_orth["audio"][f], w_orth["video"][f])))

        stab_a = float(np.mean((w_raw["audio"] @ w_raw["audio"].T)[iu]))
        stab_v = float(np.mean((w_raw["video"] @ w_raw["video"].T)[iu]))
        ceiling = float(np.sqrt(max(stab_a, 0.0) * max(stab_v, 0.0)))

        stab_a_orth = float(np.mean((w_orth["audio"] @ w_orth["audio"].T)[iu]))
        stab_v_orth = float(np.mean((w_orth["video"] @ w_orth["video"].T)[iu]))
        ceiling_orth = float(np.sqrt(max(stab_a_orth, 0.0) * max(stab_v_orth, 0.0)))

        for m in MODALITIES:
            mean_dirs[m][l] = unit_vec(np.nanmean(w_raw[m], axis=0))
            mean_orth_dirs[m][l] = unit_vec(np.nanmean(w_orth[m], axis=0))
        shared_dirs[l] = unit_vec(mean_dirs["audio"][l] + mean_dirs["video"][l])
        shared_orth_dirs[l] = unit_vec(mean_orth_dirs["audio"][l] + mean_orth_dirs["video"][l])

        rows.append({
            "layer": l,
            "cos_raw": float(np.mean(cos_f)),
            "cos_raw_orth_confounds": float(np.mean(cos_orth_f)),
            "stability_audio": stab_a,
            "stability_video": stab_v,
            "noise_ceiling": ceiling,
            "noise_ceiling_orth": ceiling_orth,
        })

    results = pd.DataFrame(rows)
    y_perms = group_permutations(groups, y, N_PERM, SEED)
    null_cos = np.zeros((n_states, N_PERM), dtype=np.float64)
    null_cos_orth = np.zeros((n_states, N_PERM), dtype=np.float64)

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

                Wa_o = normalize_cols(orthogonalize_subspace_cols(Wa_raw, Q_ctrls[("audio", l, f)]))
                Wv_o = normalize_cols(orthogonalize_subspace_cols(Wv_raw, Q_ctrls[("video", l, f)]))
                null_cos_orth[l] += np.sum(Wa_o * Wv_o, axis=0) / N_SPLITS

    valid = np.isfinite(results["cos_raw"].to_numpy())
    null_max = np.nanmax(np.abs(null_cos[valid]), axis=0)
    null_max_orth = np.nanmax(np.abs(null_cos_orth[valid]), axis=0)

    results["p_fwer"] = [
        (1.0 + np.sum(null_max >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_raw"]
    ]
    results["p_orth_fwer"] = [
        (1.0 + np.sum(null_max_orth >= abs(v))) / (N_PERM + 1.0) if np.isfinite(v) else np.nan
        for v in results["cos_raw_orth_confounds"]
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
    )

    plot_df = results[results["layer"] >= 1]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.plot(plot_df["layer"], plot_df["noise_ceiling"], "--", color="#7f7f7f", label="Noise ceiling (raw)")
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
                "shape": list(shape),
                "alpha": alpha,
                "confound_columns": confound_cols,
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    best = results.loc[results["cos_raw_orth_confounds"].idxmax()]
    print(
        f"Picco stato {int(best['layer'])}: "
        f"cos_raw={best['cos_raw']:.4f} (p={best['p_fwer']:.5f}), "
        f"cos_orth={best['cos_raw_orth_confounds']:.4f} (p={best['p_orth_fwer']:.5f})"
    )


if __name__ == "__main__":
    main()