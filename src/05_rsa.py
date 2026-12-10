import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from config import CONFOUNDS_PATH, MODALITIES, N_PERM, SEED, parse_args

EXTRINSIC_CONFOUNDS = {
    "audio": ["audio_duration_s", "audio_log_rms", "audio_env_std"],
    "video": ["video_duration_s", "video_motion_mean", "video_motion_std"],
}


def unit(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-10 else np.full_like(x, np.nan)


def build_pair_design(meta: pd.DataFrame, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, list[str]]:
    merged = meta.copy()
    used_cols = ["audio_tokens", "video_tokens"]
    if CONFOUNDS_PATH.exists():
        conf = pd.read_csv(CONFOUNDS_PATH)
        merged = merged.merge(conf.drop(columns=["numerosity"], errors="ignore"), on="event_id", how="left")
        used_cols.extend(EXTRINSIC_CONFOUNDS["audio"] + EXTRINSIC_CONFOUNDS["video"])
    else:
        print(f"[AVVISO] {CONFOUNDS_PATH} non trovato: RSA parziale controllata solo su token count.")

    controls = []
    for m in MODALITIES:
        tok = np.log1p(merged[f"{m}_tokens"].to_numpy(dtype=np.float64))
        controls.extend([np.abs(tok[i] - tok[j]), (tok[i] + tok[j]) / 2.0])
        if CONFOUNDS_PATH.exists():
            for col in EXTRINSIC_CONFOUNDS[m]:
                vals = merged[col].to_numpy(dtype=np.float64)
                if "duration" in col or "motion" in col:
                    vals = np.log1p(np.maximum(vals, 0.0))
                vals = np.where(np.isfinite(vals), vals, np.nanmedian(vals))
                controls.extend([np.abs(vals[i] - vals[j]), (vals[i] + vals[j]) / 2.0])

    design = np.column_stack([np.ones(len(i), dtype=np.float64), rankdata(np.column_stack(controls), axis=0)])
    return design, used_cols


def residualize_columns(vecs_2d: np.ndarray, Q_d: np.ndarray) -> np.ndarray:
    """Proietta le colonne di vecs_2d (n_pairs, n_cols) sul complemento ortogonale di Q_d."""
    res = vecs_2d - Q_d @ (Q_d.T @ vecs_2d)
    res -= res.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(res, axis=0, keepdims=True)
    out = np.full_like(res, np.nan, dtype=np.float64)
    ok = norms[0] > 1e-10
    out[:, ok] = res[:, ok] / norms[:, ok]
    return out


def main() -> None:
    spec, dirs = parse_args("Representational Similarity Analysis (RSA) + Freedman-Lane FWER")
    data_dir, out_dir = dirs["hidden"], dirs["rsa"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape incompatibili con i metadata.")

    n, layers, _ = shape
    y = meta.numerosity.to_numpy(dtype=np.float64)
    groups = meta.event_id.str.replace(r"\.\d+$", "", regex=True)
    i, j = np.triu_indices(n, k=1)
    keep = groups.to_numpy()[i] != groups.to_numpy()[j]
    i, j = i[keep], j[keep]

    numerical = squareform(pdist(y[:, None], metric="cityblock"))
    rdms = {
        m: np.stack([squareform(pdist(states[m][:, l].astype(float), metric="cosine")) for l in range(layers)])
        for m in MODALITIES
    }
    np.save(out_dir / "numerical_rdm.npy", numerical)
    for m in MODALITIES:
        np.save(out_dir / f"{m}_rdm.npy", rdms[m])
    meta.assign(source_group=groups).to_csv(out_dir / "metadata.csv", index=False)

    design, confound_cols = build_pair_design(meta, i, j)
    Q_full, _ = np.linalg.qr(design, mode="reduced")

    def ranked(mat: np.ndarray) -> np.ndarray:
        v = mat[i, j]
        return rankdata(v) if np.isfinite(v).all() and np.ptp(v) > 1e-10 else np.full(len(v), np.nan)

    def residual_vec(r: np.ndarray) -> np.ndarray:
        if not np.isfinite(r).all():
            return r
        return r - Q_full @ (Q_full.T @ r)

    rows = []
    for layer in range(layers):
        ranks = {m: ranked(rdms[m][layer]) for m in MODALITIES}
        ranks["numerical"] = ranked(numerical)
        raw = {k: unit(v) for k, v in ranks.items()}
        partial = {k: unit(residual_vec(v)) for k, v in ranks.items()}
        for a, b in [("audio", "numerical"), ("video", "numerical"), ("audio", "video")]:
            rows.append({
                "layer": layer,
                "comparison": f"{a}-{b}",
                "rho": float(raw[a] @ raw[b]),
                "partial_rho": float(partial[a] @ partial[b]),
            })

    results = pd.DataFrame(rows)

    # Sottoinsieme indipendente (1 evento per gruppo sorgente) per permutazione esatta e Freedman-Lane
    idx = meta.assign(source_group=groups).sort_values("event_id").drop_duplicates("source_group").index.to_numpy()
    sub_meta = meta.iloc[idx].reset_index(drop=True)
    m_sub = len(idx)
    u, v = np.triu_indices(m_sub, k=1)
    target = y[idx]

    design_sub, _ = build_pair_design(sub_meta, u, v)
    Q_sub, _ = np.linalg.qr(design_sub, mode="reduced")

    # Vettori neurali grezzi e residualizzati per tutte le modalità e stati
    raw_vecs = []
    res_vecs = []
    for m in MODALITIES:
        for l in range(layers):
            vec = rdms[m][l][idx[u], idx[v]]
            if np.isfinite(vec).all() and np.ptp(vec) > 1e-10:
                rk = rankdata(vec)
                raw_vecs.append(unit(rk))
                res_vecs.append(residualize_columns(rk[:, None], Q_sub)[:, 0])
            else:
                raw_vecs.append(np.full(len(u), np.nan))
                res_vecs.append(np.full(len(u), np.nan))

    M_raw = np.stack(raw_vecs)   # (2*layers, n_sub_pairs)
    M_res = np.stack(res_vecs)   # (2*layers, n_sub_pairs)
    good = np.isfinite(M_raw).all(axis=1) & np.isfinite(M_res).all(axis=1)

    y_rk = rankdata(np.abs(target[u] - target[v]))
    obs_raw = M_raw[good] @ unit(y_rk)
    obs_partial = M_res[good] @ residualize_columns(y_rk[:, None], Q_sub)[:, 0]

    # Statistica osservata audio-video sul subset indipendente
    av_raw_obs = np.full(layers, np.nan)
    av_res_obs = np.full(layers, np.nan)
    for l in range(layers):
        va_raw, vv_raw = M_raw[l], M_raw[layers + l]
        va_res, vv_res = M_res[l], M_res[layers + l]
        if np.isfinite(va_raw).all() and np.isfinite(vv_raw).all():
            av_raw_obs[l] = float(va_raw @ vv_raw)
            av_res_obs[l] = float(va_res @ vv_res)

    rng = np.random.default_rng(SEED)
    null_max_raw = np.empty(N_PERM)
    null_max_partial = np.empty(N_PERM)
    null_max_av_raw = np.empty(N_PERM)
    null_max_av_res = np.empty(N_PERM)

    with threadpool_limits(limits=2):
        for start in range(0, N_PERM, 100):
            bsz = min(100, N_PERM - start)
            perms = np.stack([rng.permutation(target) for _ in range(bsz)])

            # 1. Test RSA numerica (grezza + Freedman-Lane)
            rY = rankdata(np.abs(perms[:, u] - perms[:, v]), axis=1).T  # (n_pairs, bsz)
            rY_raw_unit = (rY - rY.mean(axis=0, keepdims=True)) / np.linalg.norm(
                rY - rY.mean(axis=0, keepdims=True), axis=0, keepdims=True
            )
            rY_res_unit = residualize_columns(rY, Q_sub)

            null_max_raw[start:start + bsz] = np.abs(M_raw[good] @ rY_raw_unit).max(axis=0)
            null_max_partial[start:start + bsz] = np.abs(M_res[good] @ rY_res_unit).max(axis=0)

            # 2. Test RSA audio-video (permutazione degli indici della modalità video)
            av_batch_raw = np.zeros((layers, bsz))
            av_batch_res = np.zeros((layers, bsz))
            for b in range(bsz):
                p_idx = rng.permutation(m_sub)
                # Rimappa le coppie (u, v) sotto la permutazione p_idx
                pu, pv = p_idx[u], p_idx[v]
                for l in range(layers):
                    if not (np.isfinite(av_raw_obs[l]) and np.isfinite(av_res_obs[l])):
                        continue
                    v_perm = rdms["video"][l][idx[pu], idx[pv]]
                    rk_p = rankdata(v_perm)
                    av_batch_raw[l, b] = abs(M_raw[l] @ unit(rk_p))
                    av_batch_res[l, b] = abs(M_res[l] @ residualize_columns(rk_p[:, None], Q_sub)[:, 0])
            null_max_av_raw[start:start + bsz] = np.nanmax(av_batch_raw, axis=0)
            null_max_av_res[start:start + bsz] = np.nanmax(av_batch_res, axis=0)

    tests = pd.DataFrame([(m, l) for m in MODALITIES for l in range(layers)], columns=["modality", "layer"])
    tests.loc[good, "rho_subset"] = obs_raw
    tests.loc[good, "partial_rho_subset"] = obs_partial
    tests.loc[good, "p_fwer"] = (1.0 + (null_max_raw[:, None] >= np.abs(obs_raw)).sum(axis=0)) / (N_PERM + 1.0)
    tests.loc[good, "p_partial_fwer"] = (1.0 + (null_max_partial[:, None] >= np.abs(obs_partial)).sum(axis=0)) / (N_PERM + 1.0)

    # Aggiunge i test FWER di audio-video
    av_tests = pd.DataFrame({
        "modality": "audio-video",
        "layer": np.arange(layers),
        "rho_subset": av_raw_obs,
        "partial_rho_subset": av_res_obs,
        "p_fwer": [(1.0 + np.sum(null_max_av_raw >= abs(val))) / (N_PERM + 1.0) if np.isfinite(val) else np.nan for val in av_raw_obs],
        "p_partial_fwer": [(1.0 + np.sum(null_max_av_res >= abs(val))) / (N_PERM + 1.0) if np.isfinite(val) else np.nan for val in av_res_obs],
    })
    all_tests = pd.concat([tests, av_tests], ignore_index=True)
    all_tests.to_csv(out_dir / "permutation.csv", index=False)
    sub_meta.to_csv(out_dir / "permutation_subset.csv", index=False)

    # Unisce i p_fwer nella tabella metrics.csv principale
    all_tests["comparison"] = all_tests["modality"].replace({"audio": "audio-numerical", "video": "video-numerical"})
    results = results.merge(
        all_tests[["comparison", "layer", "p_fwer", "p_partial_fwer"]],
        on=["comparison", "layer"],
        how="left",
    )
    results.to_csv(out_dir / "metrics.csv", index=False)

    for col in ("rho", "partial_rho"):
        ax = results.pivot(index="layer", columns="comparison", values=col).plot(figsize=(9, 4))
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"RSA ({spec.key}) — {col}", xlabel="State index", ylabel=col, ylim=(-1, 1))
        plt.tight_layout()
        plt.savefig(out_dir / f"{col}.png", dpi=200)
        plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "shape": list(shape),
                "n_source_groups": int(groups.nunique()),
                "confound_columns": confound_cols,
                "permutation_method": "Freedman-Lane exact group-subset permutation",
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(results.loc[results.groupby("comparison").partial_rho.idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()