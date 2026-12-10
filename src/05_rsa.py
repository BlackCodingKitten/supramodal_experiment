import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from config import MODALITIES, N_PERM, SEED, parse_args


def unit(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-10 else np.full_like(x, np.nan)


def main() -> None:
    spec, dirs = parse_args("Representational Similarity Analysis (RSA)")
    data_dir, out_dir = dirs["hidden"], dirs["rsa"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape incompatibili con i metadata.")

    n, layers, _ = shape
    y = meta.numerosity.to_numpy(dtype=float)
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

    controls = []
    for m in MODALITIES:
        tok = np.log1p(meta[f"{m}_tokens"].to_numpy(dtype=float))
        controls.extend([np.abs(tok[i] - tok[j]), (tok[i] + tok[j]) / 2])
    design = np.column_stack([np.ones(len(i)), rankdata(np.column_stack(controls), axis=0)])

    def ranked(mat: np.ndarray) -> np.ndarray:
        v = mat[i, j]
        return rankdata(v) if np.isfinite(v).all() and np.ptp(v) > 1e-10 else np.full(len(v), np.nan)

    def residual(r: np.ndarray) -> np.ndarray:
        return r - design @ np.linalg.lstsq(design, r, rcond=None)[0] if np.isfinite(r).all() else r

    rows = []
    for layer in range(layers):
        ranks = {m: ranked(rdms[m][layer]) for m in MODALITIES}
        ranks["numerical"] = ranked(numerical)
        raw = {k: unit(v) for k, v in ranks.items()}
        partial = {k: unit(residual(v)) for k, v in ranks.items()}
        for a, b in [("audio", "numerical"), ("video", "numerical"), ("audio", "video")]:
            rows.append({"layer": layer, "comparison": f"{a}-{b}", "rho": raw[a] @ raw[b], "partial_rho": partial[a] @ partial[b]})

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "metrics.csv", index=False)

    idx = meta.assign(source_group=groups).sort_values("event_id").drop_duplicates("source_group").index.to_numpy()
    u, v = np.triu_indices(len(idx), k=1)
    target = y[idx]
    matrices = np.stack([
        unit(rankdata(r[idx[u], idx[v]]))
        if np.isfinite(r[idx[u], idx[v]]).all() and np.ptp(r[idx[u], idx[v]]) > 1e-10
        else np.full(len(u), np.nan)
        for m in MODALITIES
        for r in rdms[m]
    ])
    good = np.isfinite(matrices).all(axis=1)
    observed = matrices[good] @ unit(rankdata(np.abs(target[u] - target[v])))

    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERM)
    with threadpool_limits(limits=2):
        for start in range(0, N_PERM, 100):
            perm = np.stack([rng.permutation(target) for _ in range(min(100, N_PERM - start))])
            ranks = rankdata(np.abs(perm[:, u] - perm[:, v]), axis=1)
            ranks -= ranks.mean(axis=1, keepdims=True)
            ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
            null_max[start:start + len(ranks)] = np.abs(matrices[good] @ ranks.T).max(axis=0)

    tests = pd.DataFrame([(m, l) for m in MODALITIES for l in range(layers)], columns=["modality", "layer"])
    tests.loc[good, "rho_subset"] = observed
    tests.loc[good, "p_fwer"] = (1 + (null_max[:, None] >= np.abs(observed)).sum(axis=0)) / (N_PERM + 1)
    tests.to_csv(out_dir / "permutation.csv", index=False)
    meta.iloc[idx].to_csv(out_dir / "permutation_subset.csv", index=False)

    for col in ("rho", "partial_rho"):
        ax = results.pivot(index="layer", columns="comparison", values=col).plot(figsize=(9, 4))
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"RSA ({spec.key}) — {col}", xlabel="State index", ylabel=col, ylim=(-1, 1))
        plt.tight_layout()
        plt.savefig(out_dir / f"{col}.png", dpi=200)
        plt.close()

    (out_dir / "config.json").write_text(
        json.dumps({"model": spec.key, "shape": list(shape), "n_source_groups": int(groups.nunique()), "n_permutations": N_PERM}, indent=2),
        encoding="utf-8",
    )
    print(results.loc[results.groupby("comparison").partial_rho.idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()