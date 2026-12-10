import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import (
    MODALITIES,
    N_BOOT,
    N_PERM,
    SEED,
    exact_group_permutations,
    extract_source_groups,
    get_prefill_length_col,
    parse_args,
    require_files,
    set_global_seed,
)

# Predittori teorici e di controllo per RSA e Multiple Regression RSA
THEORETICAL_MODELS = [
    "numerical_abs",
    "numerical_log",
    "numerical_category",
    "numerical_identity",
]
CONFOUND_MODELS_BASE = [
    "duration",
    "rhythmic_regularity",
    "sequence_length",
    "acoustic_energy",
    "visual_motion",
]


def _safe_col(df: pd.DataFrame, col: str, fallback: np.ndarray) -> np.ndarray:
    if col not in df.columns:
        return fallback.copy()
    vals = df[col].to_numpy(dtype=np.float64)
    med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
    return np.where(np.isfinite(vals), vals, med)


def _numer_category(y: np.ndarray) -> np.ndarray:
    """Partiziona la numerosità in fasce cognitive: subitizing (<=3), media (4-6), alta (>=7)."""
    cats = np.zeros_like(y, dtype=int)
    cats[(y >= 4) & (y <= 6)] = 1
    cats[y >= 7] = 2
    return cats


def build_theoretical_rdms(meta: pd.DataFrame, confounds_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Costruisce tutte le RDM teoriche e dei confondenti (N x N) con metadata espliciti."""
    merged = meta.copy()
    notes: list[str] = []
    has_conf = confounds_path.exists()
    if has_conf:
        conf = pd.read_csv(confounds_path)
        merged = merged.merge(conf.drop(columns=["numerosity"], errors="ignore"), on="event_id", how="left")
    else:
        notes.append(f"File {confounds_path} assente: confondenti fisici estrinseci impostati a proxy neutri.")

    n = len(merged)
    y = merged["numerosity"].to_numpy(dtype=np.float64)
    log_y = np.log(np.maximum(y, 1e-6))
    cats = _numer_category(y)

    # Durata complessiva dello stimolo (media log-durata tra audio e video)
    dur_a = _safe_col(merged, "audio_duration_s", np.ones(n))
    dur_v = _safe_col(merged, "video_duration_s", dur_a)
    dur_mean = 0.5 * (np.maximum(dur_a, 1e-3) + np.maximum(dur_v, 1e-3))
    log_dur = np.log1p(dur_mean)

    # Frequenza media degli eventi f = N / D (esplicita in confounds o calcolata da N / durata)
    rate_hz = _safe_col(merged, "event_rate_hz", y / dur_mean)
    log_rate = np.log1p(np.maximum(rate_hz, 0.0))

    # Regolarità ritmica: usa ioi_cv / rhythmic_regularity se disponibile, altrimenti proxy da modulazione inviluppo/moto
    if "rhythmic_regularity" in merged.columns:
        rhythm = _safe_col(merged, "rhythmic_regularity", np.zeros(n))
    elif "ioi_cv" in merged.columns:
        rhythm = _safe_col(merged, "ioi_cv", np.zeros(n))
    else:
        env_std = _safe_col(merged, "audio_env_std", np.zeros(n))
        mot_std = _safe_col(merged, "video_motion_std", np.zeros(n))
        mot_mean = np.maximum(_safe_col(merged, "video_motion_mean", np.ones(n)), 1e-6)
        rhythm = 0.5 * (env_std + mot_std / mot_mean)
        notes.append("rhythmic_regularity stimata tramite dispersione normalizzata inviluppo/movimento.")

    # Lunghezza sequenze di prefill (media tra audio e video per RDM condivisa, più modali specifiche)
    tok_a = np.log1p(merged[get_prefill_length_col(merged, "audio")].to_numpy(dtype=np.float64))
    tok_v = np.log1p(merged[get_prefill_length_col(merged, "video")].to_numpy(dtype=np.float64))
    tok_mean = 0.5 * (tok_a + tok_v)

    # Energia acustica e movimento visivo
    aud_energy = _safe_col(merged, "audio_log_rms", np.zeros(n))
    vid_mot_mean = np.log1p(np.maximum(_safe_col(merged, "video_motion_mean", np.zeros(n)), 0.0))
    vid_mot_std = np.log1p(np.maximum(_safe_col(merged, "video_motion_std", np.zeros(n)), 0.0))
    vid_motion_vec = np.column_stack([vid_mot_mean, vid_mot_std])

    rdms: dict[str, np.ndarray] = {
        "numerical_abs": squareform(pdist(y[:, None], metric="cityblock")),
        "numerical_log": squareform(pdist(log_y[:, None], metric="cityblock")),
        "numerical_category": (cats[:, None] != cats[None, :]).astype(np.float64),
        "numerical_identity": (y[:, None] != y[None, :]).astype(np.float64),
        "duration": squareform(pdist(log_dur[:, None], metric="cityblock")),
        "event_rate": squareform(pdist(log_rate[:, None], metric="cityblock")),
        "rhythmic_regularity": squareform(pdist(rhythm[:, None], metric="cityblock")),
        "sequence_length": squareform(pdist(tok_mean[:, None], metric="cityblock")),
        "sequence_length_audio": squareform(pdist(tok_a[:, None], metric="cityblock")),
        "sequence_length_video": squareform(pdist(tok_v[:, None], metric="cityblock")),
        "acoustic_energy": squareform(pdist(aud_energy[:, None], metric="cityblock")),
        "visual_motion": squareform(pdist(vid_motion_vec, metric="euclidean")),
    }
    return rdms, notes


def compute_neural_rdms(states: np.ndarray) -> np.ndarray:
    """Calcola le RDM 1 - Pearson correlation per ciascuno stato l in [0..n_states-1]."""
    n_samples, n_states, _ = states.shape
    rdms = np.empty((n_states, n_samples, n_samples), dtype=np.float64)
    for l in range(n_states):
        X = np.asarray(states[:, l, :], dtype=np.float64)
        Xc = X - X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(Xc, axis=1, keepdims=True)
        Xn = np.where(norms > 1e-12, Xc / norms, 0.0)
        corr = np.clip(Xn @ Xn.T, -1.0, 1.0)
        rdm = 1.0 - corr
        np.fill_diagonal(rdm, 0.0)
        rdms[l] = rdm
    return rdms


def zscore_vec(v: np.ndarray) -> np.ndarray:
    vc = v - np.mean(v)
    sd = float(np.std(vc))
    return vc / sd if sd > 1e-12 else np.zeros_like(vc)


def rank_zscore_vec(v: np.ndarray) -> np.ndarray:
    return zscore_vec(rankdata(v))


def partial_rank_corr(x_vec: np.ndarray, y_vec: np.ndarray, C_mat: np.ndarray) -> float:
    """Correlazione parziale sui ranghi controllando linearmente le colonne di C_mat."""
    rx = rank_zscore_vec(x_vec)
    ry = rank_zscore_vec(y_vec)
    if C_mat.shape[1] == 0:
        return float(np.mean(rx * ry))
    Rc = np.column_stack([rank_zscore_vec(C_mat[:, j]) for j in range(C_mat.shape[1])])
    # Proiezione ortogonale tramite SVD (robusta anche con predittori parzialmente collineari)
    U, s, _ = np.linalg.svd(Rc, full_matrices=False)
    keep = s > 1e-8
    if np.any(keep):
        Uk = U[:, keep]
        rx = rx - Uk @ (Uk.T @ rx)
        ry = ry - Uk @ (Uk.T @ ry)
    nx, ny = np.linalg.norm(rx), np.linalg.norm(ry)
    if nx < 1e-12 or ny < 1e-12:
        return np.nan
    return float(np.dot(rx, ry) / (nx * ny))


def mr_rsa_fit(neural_vec: np.ndarray, design_rz: np.ndarray) -> tuple[np.ndarray, float]:
    """Multiple Regression RSA sui ranghi standardizzati: restituisce beta e R^2."""
    y_rz = rank_zscore_vec(neural_vec)
    beta, _, _, _ = np.linalg.lstsq(design_rz, y_rz, rcond=None)
    y_hat = design_rz @ beta
    r2 = float(np.clip(1.0 - np.mean((y_rz - y_hat) ** 2), -1.0, 1.0))
    return beta, r2


def generate_rdm_group_permutations(groups: pd.Series, n_perm: int, seed: int) -> np.ndarray:
    """Genera permutazioni di indici di riga/colonna della RDM rispettando i gruppi sorgente."""
    idx = np.arange(len(groups), dtype=int)
    return exact_group_permutations(groups, idx, n_perm, seed)


def cluster_bootstrap_rsa(
    neural_rdm: np.ndarray,
    target_rdm: np.ndarray,
    confound_rdms: list[np.ndarray],
    groups: pd.Series,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Bootstrap a livello di gruppo sorgente rispettando la dipendenza tra celle della RDM."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups.to_numpy(), return_inverse=True)
    group_indices = [np.where(inv == g)[0] for g in range(len(uniq))]
    n_g = len(uniq)

    rho_boot = np.full(n_boot, np.nan)
    prho_boot = np.full(n_boot, np.nan)

    for b in range(n_boot):
        sampled_g = rng.integers(0, n_g, size=n_g)
        # Costruisce campioni appaiati tra cluster distinti campionati nel bootstrap
        idx_list = []
        cluster_labels = []
        for draw_id, g in enumerate(sampled_g):
            members = group_indices[g]
            idx_list.append(members)
            cluster_labels.extend([draw_id] * len(members))
        idx = np.concatenate(idx_list)
        cl = np.array(cluster_labels)
        tri_i, tri_j = np.triu_indices(len(idx), k=1)
        valid_pairs = cl[tri_i] != cl[tri_j]
        if valid_pairs.sum() < 10:
            continue
        ii, jj = idx[tri_i[valid_pairs]], idx[tri_j[valid_pairs]]
        nv = neural_rdm[ii, jj]
        tv = target_rdm[ii, jj]
        if np.ptp(nv) > 1e-12 and np.ptp(tv) > 1e-12:
            rho_boot[b] = spearmanr(nv, tv).statistic
            C_b = np.column_stack([cr[ii, jj] for cr in confound_rdms]) if confound_rdms else np.empty((len(ii), 0))
            prho_boot[b] = partial_rank_corr(nv, tv, C_b)

    return (
        float(np.nanpercentile(rho_boot, 2.5)),
        float(np.nanpercentile(rho_boot, 97.5)),
        float(np.nanpercentile(prho_boot, 2.5)),
        float(np.nanpercentile(prho_boot, 97.5)),
    )


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("RSA, Partial RSA e Multiple Regression RSA con controlli e FWER")
    data_dir, out_dir = dirs["hidden"], dirs["rsa"]
    confounds_path = dirs["confounds_path"]
    require_files([data_dir / "metadata.csv", data_dir / "audio.npy", data_dir / "video.npy"], "03_extract_hidden_states.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    n_samples, n_states, _ = states["audio"].shape
    groups = extract_source_groups(meta)
    g_arr = groups.to_numpy()

    # Coppie triangolari superiori esclusivamente tra gruppi sorgente distinti (zero leakage intra-evento)
    tri_i, tri_j = np.triu_indices(n_samples, k=1)
    between_mask = g_arr[tri_i] != g_arr[tri_j]
    ii, jj = tri_i[between_mask], tri_j[between_mask]

    theo_rdms, notes = build_theoretical_rdms(meta, confounds_path)
    np.save(out_dir / "numerical_rdm.npy", theo_rdms["numerical_abs"])
    np.savez(out_dir / "theoretical_rdms.npz", **theo_rdms)

    neural_rdms = {m: compute_neural_rdms(states[m]) for m in MODALITIES}
    for m in MODALITIES:
        np.save(out_dir / f"{m}_rdm.npy", neural_rdms[m])

    # Permutazioni di gruppo sull'ordine degli stimoli (preservano la geometria della matrice RDM)
    perm_orders = generate_rdm_group_permutations(groups, N_PERM, SEED)

    # Set di confondenti per Partial RSA:
    # (A) Confondenti percettivo-computazionali base (senza event_rate per non assorbire N = rate * duration)
    # (B) Confondenti estesi includendo anche event_rate (test stringente su numerosità pura oltre frequenza)
    conf_keys_base = ["duration", "rhythmic_regularity", "sequence_length", "acoustic_energy", "visual_motion"]
    conf_keys_plus_rate = conf_keys_base + ["event_rate"]

    C_base_vec = np.column_stack([theo_rdms[k][ii, jj] for k in conf_keys_base])
    C_rate_vec = np.column_stack([theo_rdms[k][ii, jj] for k in conf_keys_plus_rate])

    comparisons = [
        ("audio-numerical_abs", "audio", "numerical_abs"),
        ("audio-numerical_log", "audio", "numerical_log"),
        ("audio-numerical_category", "audio", "numerical_category"),
        ("video-numerical_abs", "video", "numerical_abs"),
        ("video-numerical_log", "video", "numerical_log"),
        ("video-numerical_category", "video", "numerical_category"),
        ("audio-video", "audio", "video"),
    ]

    rows = []
    null_rho = {c[0]: np.full((n_states, N_PERM), np.nan) for c in comparisons}
    null_prho_base = {c[0]: np.full((n_states, N_PERM), np.nan) for c in comparisons}
    null_prho_rate = {c[0]: np.full((n_states, N_PERM), np.nan) for c in comparisons}

    # Pre-calcola vettori permutati delle RDM teoriche/confondenti per velocizzare il permutation test
    perm_theo_vecs: dict[str, np.ndarray] = {}
    for k in set(THEORETICAL_MODELS + conf_keys_plus_rate):
        mat = theo_rdms[k]
        p_vecs = np.empty((len(ii), N_PERM), dtype=np.float64)
        for b in range(N_PERM):
            p = perm_orders[:, b]
            p_vecs[:, b] = mat[p[ii], p[jj]]
        perm_theo_vecs[k] = p_vecs

    # Multiple Regression RSA design matrix (predittori principali non perfettamente collineari)
    mr_predictors = [
        "numerical_abs",
        "numerical_log",
        "numerical_category",
        "duration",
        "rhythmic_regularity",
        "sequence_length",
        "acoustic_energy",
        "visual_motion",
    ]
    mr_design_rz = np.column_stack([rank_zscore_vec(theo_rdms[k][ii, jj]) for k in mr_predictors])
    mr_rows = []
    null_mr_beta = {
        (m, pred): np.full((n_states, N_PERM), np.nan)
        for m in MODALITIES
        for pred in mr_predictors
    }

    with threadpool_limits(limits=2):
        for l in tqdm(range(n_states), desc=f"RSA + Partial + MR-RSA ({spec.key})", unit="state"):
            vec_a = neural_rdms["audio"][l][ii, jj]
            vec_v = neural_rdms["video"][l][ii, jj]

            # 1. RSA Standard e Partial RSA
            for comp_name, mod_src, target_key in comparisons:
                src_rdm = neural_rdms[mod_src][l]
                x_vec = vec_a if mod_src == "audio" else vec_v
                if target_key == "video":
                    tgt_rdm = neural_rdms["video"][l]
                    y_vec = vec_v
                else:
                    tgt_rdm = theo_rdms[target_key]
                    y_vec = tgt_rdm[ii, jj]

                rho_obs = float(spearmanr(x_vec, y_vec).statistic)
                prho_base_obs = partial_rank_corr(x_vec, y_vec, C_base_vec)
                prho_rate_obs = partial_rank_corr(x_vec, y_vec, C_rate_vec)

                # Bootstrap CI ogni 2 layer o tutti i layer (calcolo esatto su tutti i layer)
                ci_lo, ci_hi, pci_lo, pci_hi = cluster_bootstrap_rsa(
                    src_rdm,
                    tgt_rdm,
                    [theo_rdms[k] for k in conf_keys_base],
                    groups,
                    n_boot=min(N_BOOT, 1000),
                    seed=SEED + l * 17 + len(comp_name),
                )

                # Permutazioni di gruppo rispettando struttura RDM
                if target_key == "video":
                    for b in range(N_PERM):
                        p = perm_orders[:, b]
                        yv_p = neural_rdms["video"][l][p[ii], p[jj]]
                        null_rho[comp_name][l, b] = spearmanr(x_vec, yv_p).statistic
                        Cb_p = np.column_stack([perm_theo_vecs[k][:, b] for k in conf_keys_base])
                        Cr_p = np.column_stack([perm_theo_vecs[k][:, b] for k in conf_keys_plus_rate])
                        null_prho_base[comp_name][l, b] = partial_rank_corr(x_vec, yv_p, Cb_p)
                        null_prho_rate[comp_name][l, b] = partial_rank_corr(x_vec, yv_p, Cr_p)
                else:
                    for b in range(N_PERM):
                        yv_p = perm_theo_vecs[target_key][:, b]
                        null_rho[comp_name][l, b] = spearmanr(x_vec, yv_p).statistic
                        Cb_p = np.column_stack([perm_theo_vecs[k][:, b] for k in conf_keys_base])
                        Cr_p = np.column_stack([perm_theo_vecs[k][:, b] for k in conf_keys_plus_rate])
                        null_prho_base[comp_name][l, b] = partial_rank_corr(x_vec, yv_p, Cb_p)
                        null_prho_rate[comp_name][l, b] = partial_rank_corr(x_vec, yv_p, Cr_p)

                rows.append({
                    "layer": l,
                    "comparison": comp_name,
                    "rho": rho_obs,
                    "rho_ci_low": ci_lo,
                    "rho_ci_high": ci_hi,
                    "partial_rho": prho_base_obs,
                    "partial_ci_low": pci_lo,
                    "partial_ci_high": pci_hi,
                    "partial_rho_plus_rate": prho_rate_obs,
                    "p_raw": np.nan,
                    "p_fwer": np.nan,
                    "p_partial_fwer": np.nan,
                    "p_partial_rate_fwer": np.nan,
                })

            # 2. Multiple Regression RSA (MR-RSA) per ciascuna modalità
            for m in MODALITIES:
                n_vec = vec_a if m == "audio" else vec_v
                betas, r2_mr = mr_rsa_fit(n_vec, mr_design_rz)

                for b in range(N_PERM):
                    p = perm_orders[:, b]
                    n_vec_p = neural_rdms[m][l][p[ii], p[jj]]
                    b_perm, _ = mr_rsa_fit(n_vec_p, mr_design_rz)
                    for p_idx, pred_name in enumerate(mr_predictors):
                        null_mr_beta[(m, pred_name)][l, b] = b_perm[p_idx]

                for p_idx, pred_name in enumerate(mr_predictors):
                    mr_rows.append({
                        "layer": l,
                        "modality": m,
                        "predictor": pred_name,
                        "beta": float(betas[p_idx]),
                        "model_r2": r2_mr,
                        "p_raw": np.nan,
                        "p_fwer": np.nan,
                    })

    metrics = pd.DataFrame(rows)
    mr_df = pd.DataFrame(mr_rows)

    # Correzione FWER max-statistic attraverso tutti i layer per ciascun confronto
    for comp_name, _, _ in comparisons:
        max_rho = np.nanmax(np.abs(null_rho[comp_name]), axis=0)
        max_prho = np.nanmax(np.abs(null_prho_base[comp_name]), axis=0)
        max_prho_r = np.nanmax(np.abs(null_prho_rate[comp_name]), axis=0)

        sub_idx = metrics.index[metrics["comparison"] == comp_name]
        for idx_r in sub_idx:
            l = int(metrics.loc[idx_r, "layer"])
            obs_r = abs(metrics.loc[idx_r, "rho"])
            obs_pr = abs(metrics.loc[idx_r, "partial_rho"])
            obs_prr = abs(metrics.loc[idx_r, "partial_rho_plus_rate"])
            metrics.loc[idx_r, "p_raw"] = (1.0 + np.sum(np.abs(null_rho[comp_name][l]) >= obs_r)) / (N_PERM + 1.0)
            metrics.loc[idx_r, "p_fwer"] = (1.0 + np.sum(max_rho >= obs_r)) / (N_PERM + 1.0)
            metrics.loc[idx_r, "p_partial_fwer"] = (1.0 + np.sum(max_prho >= obs_pr)) / (N_PERM + 1.0)
            metrics.loc[idx_r, "p_partial_rate_fwer"] = (1.0 + np.sum(max_prho_r >= obs_prr)) / (N_PERM + 1.0)

    for m in MODALITIES:
        for pred_name in mr_predictors:
            max_b = np.nanmax(np.abs(null_mr_beta[(m, pred_name)]), axis=0)
            sub_idx = mr_df.index[(mr_df["modality"] == m) & (mr_df["predictor"] == pred_name)]
            for idx_r in sub_idx:
                l = int(mr_df.loc[idx_r, "layer"])
                obs_b = abs(mr_df.loc[idx_r, "beta"])
                mr_df.loc[idx_r, "p_raw"] = (1.0 + np.sum(np.abs(null_mr_beta[(m, pred_name)][l]) >= obs_b)) / (N_PERM + 1.0)
                mr_df.loc[idx_r, "p_fwer"] = (1.0 + np.sum(max_b >= obs_b)) / (N_PERM + 1.0)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    mr_df.to_csv(out_dir / "mr_rsa_metrics.csv", index=False)

    # Salva diagnostica permutazioni per trasparenza
    perm_summary = []
    for comp_name, _, _ in comparisons:
        for l in range(n_states):
            perm_summary.append({
                "comparison": comp_name,
                "layer": l,
                "null_rho_mean": float(np.nanmean(null_rho[comp_name][l])),
                "null_rho_sd": float(np.nanstd(null_rho[comp_name][l])),
                "null_partial_rho_sd": float(np.nanstd(null_prho_base[comp_name][l])),
            })
    pd.DataFrame(perm_summary).to_csv(out_dir / "permutation.csv", index=False)

    # Grafici RSA Standard, Partial RSA e MR-RSA
    for col, fname, title in [
        ("rho", "rho.png", f"RSA Standard ({spec.key})"),
        ("partial_rho", "partial_rho.png", f"Partial RSA controllata ({spec.key})"),
    ]:
        fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=200)
        ax.axhline(0, color="gray", linewidth=0.8)
        for comp_name in ["audio-numerical_abs", "audio-numerical_log", "video-numerical_abs", "video-numerical_log", "audio-video"]:
            sub = metrics[(metrics["comparison"] == comp_name) & (metrics["layer"] >= 1)].sort_values("layer")
            ax.plot(sub["layer"], sub[col], "-o", markersize=3.5, label=comp_name)
        ax.set(title=title, xlabel="State index", ylabel="Spearman rho")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=200)
        plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "n_samples": int(n_samples),
                "n_source_groups": int(groups.nunique()),
                "n_between_group_pairs": int(between_mask.sum()),
                "theoretical_rdms": list(theo_rdms.keys()),
                "partial_confounds_base": conf_keys_base,
                "partial_confounds_with_rate": conf_keys_plus_rate,
                "mr_rsa_predictors": mr_predictors,
                "permutation_scheme": "Exact source-group RDM row/column permutation",
                "n_permutations": N_PERM,
                "notes": notes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(metrics.loc[metrics.groupby("comparison")["partial_rho"].idxmax(), ["comparison", "layer", "rho", "partial_rho", "p_partial_fwer"]].to_string(index=False))


if __name__ == "__main__":
    main()