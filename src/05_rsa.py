import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from config import (
    MODALITIES,
    N_PERM,
    SEED,
    exact_group_permutations,
    orthonormal_span,
    extract_source_groups,
    get_prefill_length_col,
    parse_args,
    require_files,
    set_global_seed,
)

EXTRINSIC_CONFOUNDS = {
    "audio": ["audio_duration_s", "audio_log_rms", "audio_env_std", "audio_onset_rate"],
    "video": ["video_duration_s", "video_motion_mean", "video_motion_std", "video_motion_peak_rate"],
}
OPTIONAL_RHYTHM_COLS = ["rhythmic_regularity", "ioi_cv"]


def unit(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-10 else np.full_like(x, np.nan)


def build_pair_design(
    meta: pd.DataFrame,
    i: np.ndarray,
    j: np.ndarray,
    confounds_path: Path,
    video_perm_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    merged = meta.copy()
    used_cols = ["audio_prefill_tokens", "video_prefill_tokens"]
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
        print(f"[AVVISO] {confounds_path} non trovato: RSA parziale controllata solo su token count.")

    controls = []
    for m in MODALITIES:
        idx_map = video_perm_idx if (m == "video" and video_perm_idx is not None) else np.arange(len(merged))
        im, jm = idx_map[i], idx_map[j]
        tok_col = get_prefill_length_col(merged, m)
        tok = np.log1p(merged[tok_col].to_numpy(dtype=np.float64))
        controls.extend([np.abs(tok[im] - tok[jm]), (tok[im] + tok[jm]) / 2.0])
        if has_conf:
            for col in EXTRINSIC_CONFOUNDS[m] + OPTIONAL_RHYTHM_COLS:
                if col not in merged.columns:
                    continue
                vals = merged[col].to_numpy(dtype=np.float64)
                if "duration" in col or "motion" in col:
                    vals = np.log1p(np.maximum(vals, 0.0))
                med = np.nanmedian(vals) if np.isfinite(vals).any() else 0.0
                vals = np.where(np.isfinite(vals), vals, med)
                controls.extend([np.abs(vals[im] - vals[jm]), (vals[im] + vals[jm]) / 2.0])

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
    set_global_seed(SEED)
    spec, dirs = parse_args("Representational Similarity Analysis (RSA), raw FWER and descriptive partial RSA")
    data_dir, out_dir = dirs["hidden"], dirs["rsa"]
    confounds_path = dirs["confounds_path"]
    require_files(
        [data_dir / "metadata.csv", data_dir / "audio.npy", data_dir / "video.npy"],
        "03_extract_hidden_states.py",
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape incompatibili con i metadata.")

    n, layers, _ = shape
    y = meta.numerosity.to_numpy(dtype=np.float64)
    groups = extract_source_groups(meta)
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

    design, confound_cols = build_pair_design(meta, i, j, confounds_path)
    Q_full = orthonormal_span(design)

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
        for name, matrix in [("log_numerical", np.abs(np.log1p(y[:, None]) - np.log1p(y[None, :]))), ("categorical_numerical", (y[:, None] != y[None, :]).astype(float))]:
            rv = ranked(matrix)
            raw[name] = unit(rv)
            partial[name] = unit(residual_vec(rv))
        for a, b in [("audio", "numerical"), ("video", "numerical"), ("audio", "video"), ("audio", "log_numerical"), ("video", "log_numerical"), ("audio", "categorical_numerical"), ("video", "categorical_numerical")]:
            # Standardized multiple regression on ranks: numerical predictor + nuisance covariates.
            ra = residual_vec(ranks[a]) if a in ranks else np.full(len(i), np.nan)
            rb = residual_vec(ranks[b]) if b in ranks else residual_vec(ranked(np.abs(np.log1p(y[:, None]) - np.log1p(y[None, :]))) if b == "log_numerical" else ranked((y[:, None] != y[None, :]).astype(float)))
            den = float(rb @ rb)
            beta = float(rb @ ra / den) if den > 1e-12 else np.nan
            rows.append({
                "layer": layer,
                "rank_regression_beta": beta,
                "comparison": f"{a}-{b}",
                "rho": float(raw[a] @ raw[b]),
                "partial_rho": float(partial[a] @ partial[b]),
            })

    results = pd.DataFrame(rows)

    idx = meta.assign(source_group=groups).sort_values("event_id").drop_duplicates("source_group").index.to_numpy()
    sub_meta = meta.iloc[idx].reset_index(drop=True)
    sub_groups = extract_source_groups(sub_meta)
    m_sub = len(idx)
    u, v = np.triu_indices(m_sub, k=1)
    target = y[idx]

    design_sub, _ = build_pair_design(sub_meta, u, v, confounds_path)
    Q_sub = orthonormal_span(design_sub)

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

    M_raw = np.stack(raw_vecs)
    M_res = np.stack(res_vecs)
    good = np.isfinite(M_raw).all(axis=1)

    y_rk = rankdata(np.abs(target[u] - target[v]))
    obs_raw = M_raw[good] @ unit(y_rk)
    obs_partial = M_res[good] @ residualize_columns(y_rk[:, None], Q_sub)[:, 0]

    av_raw_obs = np.full(layers, np.nan)
    av_res_obs = np.full(layers, np.nan)
    for l in range(layers):
        va_raw, vv_raw = M_raw[l], M_raw[layers + l]
        va_res, vv_res = M_res[l], M_res[layers + l]
        if np.isfinite(va_raw).all() and np.isfinite(vv_raw).all():
            av_raw_obs[l] = float(va_raw @ vv_raw)
            av_res_obs[l] = float(va_res @ vv_res)

    y_perms_sub = exact_group_permutations(sub_groups, target, N_PERM, SEED)
    idx_perms_sub = exact_group_permutations(sub_groups, np.arange(m_sub, dtype=int), N_PERM, SEED + 1)

    null_max_raw = np.empty(N_PERM)
    null_max_av_raw = np.empty(N_PERM)

    with threadpool_limits(limits=2):
        for start in range(0, N_PERM, 100):
            bsz = min(100, N_PERM - start)
            perms = y_perms_sub[:, start : start + bsz].T

            rY = rankdata(np.abs(perms[:, u] - perms[:, v]), axis=1).T
            rY_raw_unit = (rY - rY.mean(axis=0, keepdims=True)) / np.linalg.norm(
                rY - rY.mean(axis=0, keepdims=True), axis=0, keepdims=True
            )
            null_max_raw[start : start + bsz] = np.abs(M_raw[good] @ rY_raw_unit).max(axis=0) if good.any() else np.nan

            av_batch_raw = np.zeros((layers, bsz))
            for b in range(bsz):
                p_idx = idx_perms_sub[:, start + b]
                pu, pv = p_idx[u], p_idx[v]
                for l in range(layers):
                    if not np.isfinite(av_raw_obs[l]):
                        continue
                    v_perm = rdms["video"][l][idx[pu], idx[pv]]
                    rk_p = rankdata(v_perm)
                    av_batch_raw[l, b] = abs(M_raw[l] @ unit(rk_p))
            null_max_av_raw[start : start + bsz] = np.nanmax(av_batch_raw, axis=0)

    tests = pd.DataFrame([(m, l) for m in MODALITIES for l in range(layers)], columns=["modality", "layer"])
    tests.loc[good, "rho_subset"] = obs_raw
    tests.loc[good, "partial_rho_subset"] = obs_partial
    tests.loc[good, "p_fwer"] = (1.0 + (null_max_raw[:, None] >= np.abs(obs_raw)).sum(axis=0)) / (N_PERM + 1.0) if np.isfinite(null_max_raw).all() else np.nan
    tests["p_partial_fwer"] = np.nan

    av_tests = pd.DataFrame({
        "modality": "audio-video",
        "layer": np.arange(layers),
        "rho_subset": av_raw_obs,
        "partial_rho_subset": av_res_obs,
        "p_fwer": [(1.0 + np.sum(null_max_av_raw >= abs(val))) / (N_PERM + 1.0) if np.isfinite(val) and np.isfinite(null_max_av_raw).all() else np.nan for val in av_raw_obs],
        "p_partial_fwer": np.nan,
    })
    all_tests = pd.concat([tests, av_tests], ignore_index=True)
    # Raw null only. A conditional RDM null must preserve nuisance structure; not validated.
    all_tests["p_partial_fwer"] = np.nan
    all_tests.to_csv(out_dir / "permutation.csv", index=False)
    sub_meta.to_csv(out_dir / "permutation_subset.csv", index=False)

    all_tests["comparison"] = all_tests["modality"].replace({"audio": "audio-numerical", "video": "video-numerical"})
    results = results.merge(
        all_tests[["comparison", "layer", "rho_subset", "partial_rho_subset", "p_fwer", "p_partial_fwer"]],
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
                "dataset": str(dirs["dataset_name"]),
                "shape": list(shape),
                "n_source_groups": int(groups.nunique()),
                "confound_columns": confound_cols,
                "permutation_method": "Raw group-subset label/index shuffle; partial RSA descriptive only",
                "p_values_apply_to": "rho_subset, not full-sample rho",
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    finite = results.dropna(subset=["partial_rho"])
    if not finite.empty:
        print(finite.loc[finite.groupby("comparison").partial_rho.idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()