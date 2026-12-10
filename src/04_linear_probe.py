import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import MODALITIES, N_SPLITS, parse_args


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    rho = float(spearmanr(y, pred).statistic) if np.ptp(pred) and np.ptp(y) else np.nan
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)), "spearman": rho}


def main() -> None:
    spec, dirs = parse_args("Linear probing intra- e cross-modale")
    data_dir, out_dir = dirs["hidden"], dirs["probe"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(data_dir / "metadata.csv")
    states = {m: np.load(data_dir / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    shape = states["audio"].shape
    if len(shape) != 3 or shape != states["video"].shape or shape[0] != len(meta):
        raise ValueError("Shape delle hidden states e metadata incompatibili.")
    if not meta.event_id.is_unique or not all(np.isfinite(x).all() for x in states.values()):
        raise ValueError("Eventi duplicati o attivazioni non finite.")

    _, n_states, hidden_dim = shape
    y = meta.numerosity.to_numpy(dtype=float)
    groups = meta.event_id.str.replace(r"\.\d+$", "", regex=True)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))

    fold_id = np.empty(len(meta), dtype=int)
    for fold, (_, test) in enumerate(splits):
        fold_id[test] = fold
    meta.assign(source_group=groups, fold=fold_id).to_csv(out_dir / "splits.csv", index=False)

    alpha = float(hidden_dim)
    rows, predictions = [], []

    def save(layer: int, source: str, target: str, pred: np.ndarray, kind: str) -> None:
        rows.append({"layer": layer, "train": source, "test": target, "kind": kind, **score(y, pred)})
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
        for m in MODALITIES:
            x = np.log1p(meta[[f"{m}_tokens"]].to_numpy(dtype=float))
            pred = np.empty_like(y)
            for train, test in splits:
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x[train], y[train])
                pred[test] = reg.predict(x[test])
            save(-1, m, m, pred, "token_count")

        for layer in tqdm(range(n_states), desc=f"Probe ({spec.key})", unit="state"):
            x = {m: np.asarray(states[m][:, layer, :], dtype=np.float64) for m in MODALITIES}
            for src in MODALITIES:
                pred = {m: np.empty_like(y) for m in MODALITIES}
                for train, test in splits:
                    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[src][train], y[train])
                    for tgt in MODALITIES:
                        pred[tgt][test] = reg.predict(x[tgt][test])
                for tgt in MODALITIES:
                    save(layer, src, tgt, pred[tgt], "hidden_state")

    metrics = pd.DataFrame(rows)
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
                "token_count_alpha": 1.0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    hidden = metrics[metrics.kind == "hidden_state"]
    print(hidden.loc[hidden.groupby(["train", "test"]).spearman.idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()