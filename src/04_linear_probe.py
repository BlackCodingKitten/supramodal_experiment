import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import CONFOUNDS_PATH, MODALITIES, N_BOOT, N_PERM, N_SPLITS, SEED, parse_args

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
        print(f"[AVVISO] {CONFOUNDS_PATH} non trovato: controllo solo su log1p(tokens).")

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


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    rho = float(spearmanr(y, pred).statistic) if np.ptp(pred) > 1e-12 and np.ptp(y) > 1e-12 else np.nan
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)), "spearman": rho}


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
    deltas = np.full(n_boot, np.nan)

    for b in range(n_boot):
        sampled = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([group_indices[g] for g in sampled])
        yb, pb = y[idx], pred[idx]
        maes[b] = mean_absolute_error(yb, pb)
        if np.ptp(yb) > 1e-12:
            r2s[b] = r2_score(yb, pb)
            if np.ptp(pb) > 1e-12:
                rhos[b] = spearmanr(yb, pb).statistic
                if ref_pred is not None and np.ptp(ref_pred[idx]) > 1e-12:
                    deltas[b] = rhos[b] - spearmanr(yb, ref_pred[idx]).statistic

    out = {
        "spearman_ci_low": float(np.nanpercentile(rhos, 2.5)),
        "spearman_ci_high": float(np.nanpercentile(rhos, 97.5)),
        "mae_ci_low": float(np.nanpercentile(maes, 2.5)),
        "mae_ci_high": float(np.nanpercentile(maes, 97.5)),
        "r2_ci_low": float(np.nanpercentile(r2s, 2.5)),
        "r2_ci_high": float(np.nanpercentile(r2s, 97.5)),
    }
    if ref_pred is not None:
        obs_delta = (
            float(spearmanr(y, pred).statistic - spearmanr(y, ref_pred).statistic)
            if np.ptp(pred) > 1e-12 and np.ptp(ref_pred) > 1e-12
            else np.nan
        )
        out["delta_spearman_vs_confounds"] = obs_delta
        out["delta_ci_low"] = float(np.nanpercentile(deltas, 2.5))
        out["delta_ci_high"] = float(np.nanpercentile(deltas, 97.5))
    else:
        out["delta_spearman_vs_confounds"] = np.nan
        out["delta_ci_low"] = np.nan
        out["delta_ci_high"] = np.nan
    return out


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


def unit_cols(mat: np.ndarray) -> np.ndarray:
    ranked = rankdata(mat, axis=0)
    ranked -= ranked.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(ranked, axis=0, keepdims=True)
    return np.where(norms > 1e-12, ranked / norms, np.nan)


def main() -> None:
    spec, dirs = parse_args("Linear probing intra- e cross-modale con bootstrap e permutazioni")
    data_dir, out_dir = dirs["hidden"], dirs["probe"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape delle hidden states e metadata incompatibili.")
    if not meta.event_id.is_unique or not all(np.isfinite(x).all() for x in states.values()):
        raise ValueError("Eventi duplicati o attivazioni non finite.")

    n_samples, n_states, hidden_dim = shape
    y = meta.numerosity.to_numpy(dtype=np.float64)
    groups = meta.event_id.str.replace(r"\.\d+$", "", regex=True)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    conf_mats, confound_cols = load_confound_matrices(meta)

    fold_id = np.empty(n_samples, dtype=int)
    for fold, (_, test) in enumerate(splits):
        fold_id[test] = fold
    meta.assign(source_group=groups, fold=fold_id).to_csv(out_dir / "splits.csv", index=False)

    alpha = float(hidden_dim)
    rows, predictions = [], []
    confound_preds: dict[str, np.ndarray] = {}

    def save(
        layer: int,
        source: str,
        target: str,
        pred: np.ndarray,
        kind: str,
        ref_pred: np.ndarray | None = None,
    ) -> None:
        base_metrics = score(y, pred)
        ci_metrics = cluster_bootstrap_ci(y, pred, groups, N_BOOT, SEED + layer + 10, ref_pred=ref_pred)
        rows.append({
            "layer": layer,
            "train": source,
            "test": target,
            "kind": kind,
            **base_metrics,
            **ci_metrics,
            "p_raw": np.nan,
            "p_fwer_cond": np.nan,
            "p_fwer_global": np.nan,
        })
        predictions.append(
            pd.DataFrame({
                "event_id": meta.event_id, "fold": fold_id, "layer": layer,
                "train": source, "test": target, "kind": kind, "numerosity": y, "prediction": pred,
            })
        )

    for name, stat in [("median", np.median), ("mean", np.mean)]:
        pred = np.empty_like(y)
        for train, test in splits:
            pred[test] = stat(y[train])
        save(-1, "none", "both", pred, name)

    with threadpool_limits(limits=2):
        # Baseline confondenti (token + covariate fisiche estrinseche) per ciascuna modalità
        for m in MODALITIES:
            xc = conf_mats[m]
            pred = np.empty_like(y)
            for train, test in splits:
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(xc[train], y[train])
                pred[test] = reg.predict(xc[test])
            confound_preds[m] = pred
            save(-1, m, m, pred, "confounds")

        # Prepara permutazioni sui gruppi per la distribuzione nulla FWER
        y_perms = group_permutations(groups, y, N_PERM, SEED)
        U_y_perms = unit_cols(y_perms)
        null_rhos = {
            (src, tgt): np.full((n_states, N_PERM), np.nan, dtype=np.float64)
            for src in MODALITIES
            for tgt in MODALITIES
        }

        for layer in tqdm(range(n_states), desc=f"Probe + FWER ({spec.key})", unit="state"):
            x = {m: np.asarray(states[m][:, layer, :], dtype=np.float64) for m in MODALITIES}
            pred_oof = {(src, tgt): np.empty_like(y) for src in MODALITIES for tgt in MODALITIES}
            pred_perm_oof = {
                (src, tgt): np.empty((n_samples, N_PERM), dtype=np.float64)
                for src in MODALITIES
                for tgt in MODALITIES
            }

            for train, test in splits:
                y_tr_mean = y[train].mean()
                yc_tr = y[train] - y_tr_mean
                y_perm_mean = y_perms[train].mean(axis=0, keepdims=True)
                yc_perm = y_perms[train] - y_perm_mean

                scalers = {m: StandardScaler().fit(x[m][train]) for m in MODALITIES}
                Xs_tr = {m: scalers[m].transform(x[m][train]) for m in MODALITIES}
                Xs_te = {m: scalers[m].transform(x[m][test]) for m in MODALITIES}

                for src in MODALITIES:
                    K = Xs_tr[src] @ Xs_tr[src].T + alpha * np.eye(len(train), dtype=np.float64)
                    K_inv_Xs = np.linalg.solve(K, Xs_tr[src])  # (n_tr, hidden_dim)
                    for tgt in MODALITIES:
                        # Matrice hat out-of-fold H: (n_te, n_tr)
                        H = Xs_te[tgt] @ K_inv_Xs.T
                        pred_oof[(src, tgt)][test] = y_tr_mean + H @ yc_tr
                        pred_perm_oof[(src, tgt)][test] = y_perm_mean + H @ yc_perm

            for src in MODALITIES:
                for tgt in MODALITIES:
                    # Confronta ogni probe contro i confondenti della modalità di test (e di train)
                    save(layer, src, tgt, pred_oof[(src, tgt)], "hidden_state", ref_pred=confound_preds[tgt])
                    U_p = unit_cols(pred_perm_oof[(src, tgt)])
                    null_rhos[(src, tgt)][layer] = np.sum(U_y_perms * U_p, axis=0)

    metrics = pd.DataFrame(rows)

    # Calcola p_raw, p_fwer per condizione (tra layer) e p_fwer globale (tra layer e condizioni)
    global_null_max = np.nanmax(
        np.concatenate([np.abs(null_rhos[(s, t)]) for s in MODALITIES for t in MODALITIES], axis=0),
        axis=0,
    )
    cond_null_max = {
        (s, t): np.nanmax(np.abs(null_rhos[(s, t)]), axis=0)
        for s in MODALITIES
        for t in MODALITIES
    }

    for idx_row, r in metrics[metrics.kind == "hidden_state"].iterrows():
        s, t, l = r["train"], r["test"], int(r["layer"])
        obs = abs(r["spearman"])
        if np.isfinite(obs):
            metrics.loc[idx_row, "p_raw"] = (1.0 + np.sum(np.abs(null_rhos[(s, t)][l]) >= obs)) / (N_PERM + 1.0)
            metrics.loc[idx_row, "p_fwer_cond"] = (1.0 + np.sum(cond_null_max[(s, t)] >= obs)) / (N_PERM + 1.0)
            metrics.loc[idx_row, "p_fwer_global"] = (1.0 + np.sum(global_null_max >= obs)) / (N_PERM + 1.0)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "shape": list(shape),
                "n_source_groups": int(groups.nunique()),
                "n_splits": N_SPLITS,
                "alpha": alpha,
                "confound_columns": confound_cols,
                "n_bootstrap": N_BOOT,
                "n_permutations": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    hidden = metrics[metrics.kind == "hidden_state"]
    cols_show = ["layer", "train", "test", "spearman", "spearman_ci_low", "spearman_ci_high", "delta_spearman_vs_confounds", "p_fwer_global"]
    print(hidden.loc[hidden.groupby(["train", "test"]).spearman.idxmax(), cols_show].to_string(index=False))


if __name__ == "__main__":
    main()