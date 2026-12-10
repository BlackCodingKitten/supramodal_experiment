import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CROSS_MODEL_DIR, MODELS, SEED, get_run_dirs, resolve_model, set_global_seed


def safe_read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect_model_summary(model_key: str, dataset_name: str) -> dict[str, Any] | None:
    spec = resolve_model(model_key)
    dirs = get_run_dirs(spec, dataset_name=dataset_name, prefer_existing_pilot=True)
    out_dir = dirs["out"]
    if not out_dir.exists():
        return None

    beh = safe_read_json(out_dir / "metrics.json")
    probe_csv = dirs["probe"] / "metrics.csv"
    rsa_csv = dirs["rsa"] / "metrics.csv"
    align_csv = dirs["alignment"] / "metrics.csv"
    steer_csv = dirs["steering"] / "summary.csv"
    patch_csv = dirs["patching"] / "metrics.csv"

    if beh is None and not probe_csv.exists():
        return None

    row: dict[str, Any] = {
        "model_key": spec.key,
        "model_folder": spec.folder,
        "family": spec.family,
        "architecture": spec.architecture,
        "encoder_type": spec.encoder_type if spec.encoder_type is not None else "unknown",
        "is_moe": bool(spec.is_moe) if spec.is_moe is not None else np.nan,
        "total_params_b": float(spec.total_params_b) if spec.total_params_b is not None else np.nan,
        "active_params_b": float(spec.active_params_b) if spec.active_params_b is not None else np.nan,
        "output_dir": str(out_dir),
    }

    if beh is not None:
        by_mod = beh.get("by_modality", {})
        row["audio_accuracy"] = by_mod.get("audio", {}).get("accuracy", np.nan)
        row["video_accuracy"] = by_mod.get("video", {}).get("accuracy", np.nan)
        row["audio_mae"] = by_mod.get("audio", {}).get("mae", np.nan)
        row["video_mae"] = by_mod.get("video", {}).get("mae", np.nan)
        row["agreement_valid_pairs"] = beh.get("agreement_valid_pairs", np.nan)
        row["both_correct_rate"] = beh.get("both_correct_rate", np.nan)

    if probe_csv.exists():
        pdf = pd.read_csv(probe_csv)
        if "cv_scheme" in pdf.columns:
            pdf = pdf[pdf["cv_scheme"] == "source_group_kfold"]

        for (tr, te), grp in pdf[pdf["kind"] == "hidden_state"].dropna(subset=["spearman"]).groupby(["train", "test"]):
            best = grp.loc[grp["spearman"].idxmax()]
            prefix = f"probe_{tr}_to_{te}"
            row[f"{prefix}_best_layer"] = int(best["layer"])
            row[f"{prefix}_spearman"] = float(best["spearman"])
            row[f"{prefix}_p_fwer_global"] = float(best.get("p_fwer_global", np.nan))

        for m, grp in pdf[pdf["kind"] == "combined"].dropna(subset=["delta_r2_vs_confounds"]).groupby("train"):
            best_c = grp.loc[grp["delta_r2_vs_confounds"].idxmax()]
            row[f"combined_{m}_best_layer"] = int(best_c["layer"])
            row[f"combined_{m}_delta_r2"] = float(best_c["delta_r2_vs_confounds"])
            row[f"combined_{m}_p_increment_fwer"] = float(best_c.get("p_increment_fwer", np.nan))
            row[f"combined_{m}_alpha_median"] = float(best_c.get("selected_alpha_median", np.nan))

    if rsa_csv.exists():
        rdf = pd.read_csv(rsa_csv)
        for comp, grp in rdf.dropna(subset=["partial_rho"]).groupby("comparison"):
            best_r = grp.loc[grp["partial_rho"].idxmax()]
            c_clean = comp.replace("-", "_")
            row[f"rsa_{c_clean}_best_layer"] = int(best_r["layer"])
            row[f"rsa_{c_clean}_partial_rho"] = float(best_r["partial_rho"])
            row[f"rsa_{c_clean}_p_partial_fwer"] = float(best_r.get("p_partial_fwer", np.nan))

    if align_csv.exists() and not pd.read_csv(align_csv).dropna(subset=["cos_raw_orth_confounds"]).empty:
        adf = pd.read_csv(align_csv).dropna(subset=["cos_raw_orth_confounds"])
        best_a = adf.loc[adf["cos_raw_orth_confounds"].idxmax()]
        row["align_best_layer"] = int(best_a["layer"])
        row["align_cos_raw"] = float(best_a["cos_raw"])
        row["align_cos_orth"] = float(best_a["cos_raw_orth_confounds"])
        row["align_p_orth_fwer"] = float(best_a.get("p_orth_fwer", np.nan))

    if steer_csv.exists():
        sdf = pd.read_csv(steer_csv)
        for mod in ("audio", "video"):
            sub = sdf[(sdf["modality"] == mod) & (sdf["direction"] == "shared") & (sdf["alpha"] == 2.0)]
            if not sub.empty:
                row[f"steer_{mod}_shift_plus2sd"] = float(sub["logit_shift_vs_base"].iloc[0])

    if patch_csv.exists():
        ptdf = pd.read_csv(patch_csv)
        if not ptdf.empty:
            best_p = ptdf.loc[ptdf["mean_specificity_diff"].idxmax()]
            row["patch_best_specificity"] = float(best_p["mean_specificity_diff"])
            row["patch_p_fdr_bh"] = float(best_p.get("p_fdr_bh", np.nan))

    return row


def run_cross_model_analysis(dataset_name: str = "extremcount", model_keys: list[str] | None = None) -> pd.DataFrame:
    set_global_seed(SEED)
    keys = model_keys or list(MODELS.keys())
    out_dir = CROSS_MODEL_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for k in keys:
        rec = collect_model_summary(k, dataset_name=dataset_name)
        if rec is not None:
            rows.append(rec)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "cross_model_summary.csv", index=False)
    curve_rows = []
    for rec in rows:
        base = Path(rec["output_dir"])
        hc = safe_read_json(base / "hidden_states" / "config.json") or {}
        L = hc.get("shape", [0,0,0])[1] - 1
        for rel, group_cols, cols in [("linear_probe/metrics.csv", ["train","test"], ["spearman"]), ("rsa/metrics.csv", ["comparison"], ["rho","partial_rho"]), ("probe_alignment/metrics.csv", [], ["cos_raw","cos_raw_orth_confounds","cos_haufe_pattern"])]:
            path = base / rel
            if not path.exists(): continue
            df = pd.read_csv(path)
            if "cv_scheme" in df: df = df[(df.cv_scheme=="source_group_kfold") & (df.kind=="hidden_state")]
            if df.empty: continue
            denom = L if L>0 else df.layer.max()
            if denom<=0: continue
            for key, sub in (df.groupby(group_cols) if group_cols else [("all",df)]):
                for col in cols:
                    if col not in sub: continue
                    for r in sub.itertuples():
                        curve_rows.append(dict(model_key=rec["model_key"],analysis=rel.split("/")[0],comparison=str(key),metric=col,layer=r.layer,d_norm=r.layer/denom,value=getattr(r,col)))
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(out_dir / "depth_normalized_curves.csv",index=False)
    if not curves.empty:
        for (analysis,metric,comparison), grp in curves.groupby(["analysis","metric","comparison"]):
            fig, ax = plt.subplots(figsize=(8,4))
            for k,sub in grp.groupby("model_key"):
                sub=sub.sort_values("d_norm"); ax.plot(sub.d_norm,sub.value,label=k)
            ax.set(xlabel="Relative depth",ylabel=metric,title=f"{analysis}: {comparison}"); ax.legend()
            name = "".join(c if c.isalnum() else "_" for c in f"{analysis}_{metric}_{comparison}")
            fig.tight_layout(); fig.savefig(out_dir/f"depth_{name}.png",dpi=160); plt.close(fig)

    if not summary_df.empty and "align_cos_orth" in summary_df.columns:
        valid_plot = summary_df.dropna(subset=["align_cos_orth"])
        if not valid_plot.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4), dpi=200)
            ax.bar(valid_plot["model_key"], valid_plot["align_cos_orth"], color="#2b5c8f")
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set(
                title=f"Cross-Model Supramodal Alignment ({dataset_name})",
                ylabel="Peak Orthogonal Cosine (Audio-Video)",
                ylim=(-0.2, 1.0),
            )
            plt.tight_layout()
            plt.savefig(out_dir / "cross_model_alignment.png", dpi=200)
            plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "evaluated_models": summary_df["model_key"].tolist() if not summary_df.empty else [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Analisi cross-model salvata in {out_dir / 'cross_model_summary.csv'} ({len(summary_df)} modelli).")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Sintesi comparativa cross-modello e scaling laws")
    parser.add_argument("--dataset", default="extremcount", choices=["extremcount", "synthetic"])
    parser.add_argument("--models", nargs="*", default=None, help="Lista opzionale di chiavi modello da confrontare")
    args = parser.parse_args()
    run_cross_model_analysis(dataset_name=args.dataset, model_keys=args.models)


if __name__ == "__main__":
    main()