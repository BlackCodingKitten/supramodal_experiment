import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import CROSS_MODEL_DIR, MODELS, OUT_BASE, get_run_dirs, resolve_model

TARGET_MODEL_KEYS = ["wemm-2b", "wemm-4b", "wemm-9b", "wemm-35b-a3b", "gemma4-12b"]
NORM_DEPTH_GRID = np.linspace(0.0, 1.0, 21)


def interpolate_curve(layers: np.ndarray, values: np.ndarray, grid: np.ndarray = NORM_DEPTH_GRID) -> np.ndarray:
    valid = np.isfinite(layers) & np.isfinite(values)
    if np.sum(valid) < 2:
        return np.full_like(grid, np.nan, dtype=np.float64)
    l_v, v_v = layers[valid], values[valid]
    l_max = float(np.max(l_v))
    d_norm = l_v / l_max if l_max > 0 else l_v
    order = np.argsort(d_norm)
    return np.interp(grid, d_norm[order], v_v[order])


def load_model_artifacts(model_key: str, dataset_name: str = "extremcount") -> dict[str, Any] | None:
    spec = resolve_model(model_key)
    dirs = get_run_dirs(spec, dataset_name=dataset_name)
    out_dir = dirs["out"]
    if not out_dir.exists():
        return None

    artifacts: dict[str, Any] = {"spec": spec, "dirs": dirs}
    if (out_dir / "metrics.csv").exists() or (out_dir / "metrics.json").exists():
        if (out_dir / "metrics.json").exists():
            artifacts["behavioral"] = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    if (dirs["hidden"] / "config.json").exists():
        artifacts["hidden_cfg"] = json.loads((dirs["hidden"] / "config.json").read_text(encoding="utf-8"))
    if (dirs["probe"] / "metrics.csv").exists():
        artifacts["probe"] = pd.read_csv(dirs["probe"] / "metrics.csv")
    if (dirs["rsa"] / "metrics.csv").exists():
        artifacts["rsa"] = pd.read_csv(dirs["rsa"] / "metrics.csv")
    if (dirs["alignment"] / "metrics.csv").exists():
        artifacts["alignment"] = pd.read_csv(dirs["alignment"] / "metrics.csv")
    if (dirs["steering"] / "summary.csv").exists():
        artifacts["steering"] = pd.read_csv(dirs["steering"] / "summary.csv")
    if (dirs["patching"] / "summary.csv").exists():
        artifacts["patching"] = pd.read_csv(dirs["patching"] / "summary.csv")
    return artifacts


def summarize_single_model(art: dict[str, Any]) -> dict[str, Any]:
    spec = art["spec"]
    h_cfg = art.get("hidden_cfg", {})
    rt = h_cfg.get("runtime_metadata", {})
    shape = h_cfg.get("shape", [None, None, None])

    row: dict[str, Any] = {
        "model_key": spec.key,
        "family": spec.family,
        "architecture": spec.architecture,
        "encoder_type": spec.encoder_type,
        "is_moe": spec.is_moe,
        "total_params_b": spec.total_params_b,
        "active_params_b": spec.active_params_b,
        "n_states": shape[1],
        "hidden_dim": shape[2],
        "moe_mean_entropy": (h_cfg.get("moe_routing_summary") or {}).get("mean_normalized_entropy"),
        "moe_mean_top1_prob": (h_cfg.get("moe_routing_summary") or {}).get("mean_top1_prob"),
    }

    # Comportamento (H1)
    beh = art.get("behavioral", {})
    by_mod = beh.get("by_modality", {})
    row["beh_audio_acc"] = (by_mod.get("audio") or {}).get("accuracy", np.nan)
    row["beh_video_acc"] = (by_mod.get("video") or {}).get("accuracy", np.nan)
    row["beh_agreement_valid"] = beh.get("agreement_valid_pairs", np.nan)

    # Linear Probe (H1, H2, H3)
    if "probe" in art:
        p = art["probe"]
        hid = p[p["kind"] == "hidden_state"]
        for (tr, te), grp in hid.groupby(["train", "test"]):
            best = grp.loc[grp["spearman"].idxmax()]
            l_max = float(grp["layer"].max())
            row[f"probe_{tr}_to_{te}_peak_rho"] = float(best["spearman"])
            row[f"probe_{tr}_to_{te}_peak_r2"] = float(best["r2"])
            row[f"probe_{tr}_to_{te}_peak_dnorm"] = float(best["layer"]) / l_max if l_max > 0 else np.nan
            row[f"probe_{tr}_to_{te}_p_fwer"] = float(best["p_fwer_global"])
            row[f"probe_{tr}_to_{te}_alpha_med"] = float(best.get("selected_alpha_median", np.nan))

        comb = p[p["kind"] == "combined"]
        for m, grp in comb.groupby("train"):
            best_c = grp.loc[grp["delta_r2_vs_confounds"].idxmax()]
            row[f"probe_{m}_delta_r2_beyond_confounds"] = float(best_c["delta_r2_vs_confounds"])
            row[f"probe_{m}_p_increment_fwer"] = float(best_c.get("p_increment_fwer", np.nan))

    # RSA (H4)
    if "rsa" in art:
        r = art["rsa"]
        for comp, grp in r.groupby("comparison"):
            best = grp.loc[grp["partial_rho"].idxmax()]
            l_max = float(grp["layer"].max())
            row[f"rsa_{comp}_peak_rho"] = float(best["rho"])
            row[f"rsa_{comp}_peak_partial_rho"] = float(best["partial_rho"])
            row[f"rsa_{comp}_peak_dnorm"] = float(best["layer"]) / l_max if l_max > 0 else np.nan
            row[f"rsa_{comp}_p_partial_fwer"] = float(best["p_partial_fwer"])

    # Alignment (H2, H3, H4)
    if "alignment" in art:
        a = art["alignment"]
        sub_a = a[a["layer"] >= 1] if (a["layer"] >= 1).any() else a
        l_max = float(a["layer"].max())
        best_w = sub_a.loc[sub_a["cos_raw_orth_confounds"].idxmax()]
        row["align_peak_cos_w_raw"] = float(best_w["cos_raw"])
        row["align_peak_cos_w_orth"] = float(best_w["cos_raw_orth_confounds"])
        row["align_peak_dnorm"] = float(best_w["layer"]) / l_max if l_max > 0 else np.nan
        row["align_p_orth_fwer"] = float(best_w["p_orth_fwer"])
        if "cos_haufe_orth_confounds" in sub_a.columns:
            best_h = sub_a.loc[sub_a["cos_haufe_orth_confounds"].idxmax()]
            row["align_peak_cos_haufe_orth"] = float(best_h["cos_haufe_orth_confounds"])
            row["align_p_haufe_orth_fwer"] = float(best_h["p_haufe_orth_fwer"])

    # Causal Steering & Patching (H5)
    if "steering" in art:
        st = art["steering"]
        sh_pos = st[(st["direction"] == "shared") & (st["alpha"] == 2.0)]
        sh_neg = st[(st["direction"] == "shared") & (st["alpha"] == -2.0)]
        if not sh_pos.empty and not sh_neg.empty:
            row["steer_shared_dose_span"] = float(sh_pos["logit_shift_vs_base"].mean() - sh_neg["logit_shift_vs_base"].mean())
            row["steer_shared_specificity_orth"] = float(sh_pos["specificity_vs_orthogonal"].mean())

    if "patching" in art:
        pt = art["patching"]
        xm = pt[(pt["condition"] == "numerical_subspace") & (pt["transfer"].isin(["audio->video", "video->audio"]))]
        if not xm.empty:
            best_p = xm.loc[xm["mean_nti"].idxmax()]
            row["patch_xmodal_peak_nti"] = float(best_p["mean_nti"])
            row["patch_xmodal_peak_pos"] = str(best_p["position"])
            row["patch_xmodal_specificity_orth"] = float(best_p["specificity_vs_orthogonal"])

    return row


def evaluate_hypotheses(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Valuta sistematicamente le ipotesi falsificabili H1..H6 sui modelli disponibili."""
    report: dict[str, Any] = {"models_evaluated": summary_df["model_key"].tolist()}

    # H1: Numerical encoding (decodifica intra-modale significativa anche con bassa accuratezza comportamentale)
    h1_cols = [c for c in ("probe_audio_to_audio_p_fwer", "probe_video_to_video_p_fwer") if c in summary_df.columns]
    report["H1_numerical_encoding"] = {
        "supported_models": summary_df.loc[(summary_df[h1_cols] < 0.05).any(axis=1), "model_key"].tolist() if h1_cols else [],
        "criterion": "p_fwer_global < 0.05 nella decodifica intra-modale indipendentemente dall'accuratezza comportamentale",
    }

    # H2: Cross-modal generalization
    h2_cols = [c for c in ("probe_audio_to_video_p_fwer", "probe_video_to_audio_p_fwer") if c in summary_df.columns]
    report["H2_cross_modal_generalization"] = {
        "supported_models": summary_df.loc[(summary_df[h2_cols] < 0.05).any(axis=1), "model_key"].tolist() if h2_cols else [],
        "criterion": "p_fwer_global < 0.05 nel transfer cross-modale (audio->video o video->audio)",
    }

    # H3: Perceptual invariance
    h3_cols = [c for c in ("probe_audio_p_increment_fwer", "probe_video_p_increment_fwer") if c in summary_df.columns]
    report["H3_perceptual_invariance"] = {
        "supported_models": summary_df.loc[(summary_df[h3_cols] < 0.05).any(axis=1), "model_key"].tolist() if h3_cols else [],
        "criterion": "p_increment_fwer < 0.05 per Delta R^2 oltre tutti i confondenti temporali e percettivi",
    }

    # H4: Shared representational geometry
    if "rsa_audio-video_p_partial_fwer" in summary_df.columns and "align_p_orth_fwer" in summary_df.columns:
        h4_mask = (summary_df["rsa_audio-video_p_partial_fwer"] < 0.05) & (summary_df["align_p_orth_fwer"] < 0.05)
        report["H4_shared_representational_geometry"] = {
            "supported_models": summary_df.loc[h4_mask, "model_key"].tolist(),
            "criterion": "Partial RSA Audio-Video significativa e allineamento direzionale ortogonale ai confondenti significativo",
        }

    # H5: Causal relevance
    h5_models = []
    if "steer_shared_specificity_orth" in summary_df.columns:
        h5_models = summary_df.loc[summary_df["steer_shared_specificity_orth"].abs() > 0.10, "model_key"].tolist()
    report["H5_causal_relevance"] = {
        "candidate_models": h5_models,
        "criterion": "Effetto causale specifico rispetto ai controlli ortogonali nello steering e/o activation patching",
    }

    # H6: Scaling and architecture
    wemm_dense = summary_df[summary_df["model_key"].isin(["wemm-2b", "wemm-4b", "wemm-9b"])].sort_values("active_params_b")
    scaling_info: dict[str, Any] = {}
    if len(wemm_dense) >= 2 and "align_peak_cos_w_orth" in wemm_dense.columns:
        rho_sc = spearmanr(wemm_dense["active_params_b"], wemm_dense["align_peak_cos_w_orth"]).statistic
        scaling_info["wemm_dense_scaling_spearman_align"] = float(rho_sc)
    report["H6_scaling_and_architecture"] = {
        **scaling_info,
        "methodological_caveat": (
            "Le differenze tra WeMM e Gemma-4-12B-Unified riflettono congiuntamente architettura "
            "(encoder dedicati vs encoder-free), dati di pretraining, tokenizer e strategie di fusione multimodale."
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Confronto sistematico cross-modello lungo la profondità relativa")
    parser.add_argument("--models", nargs="+", default=TARGET_MODEL_KEYS, help="Chiavi modelli da confrontare")
    parser.add_argument("--dataset", default="extremcount", choices=["extremcount", "synthetic"])
    args = parser.parse_args()

    out_dir = CROSS_MODEL_DIR if args.dataset == "extremcount" else OUT_BASE / f"cross_model_analysis_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, dict[str, Any]] = {}
    for mk in args.models:
        art = load_model_artifacts(mk, dataset_name=args.dataset)
        if art is not None:
            loaded[mk] = art

    if not loaded:
        raise FileNotFoundError(f"Nessun output trovato per i modelli {args.models} su dataset='{args.dataset}'.")

    summary_rows = [summarize_single_model(art) for art in loaded.values()]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "cross_model_summary.csv", index=False)

    # Curve normalizzate lungo d_norm = layer_index / total_layers
    curve_rows = []
    for mk, art in loaded.items():
        if "probe" in art:
            hid = art["probe"][art["probe"]["kind"] == "hidden_state"]
            for (tr, te), grp in hid.groupby(["train", "test"]):
                grp_s = grp.sort_values("layer")
                interp = interpolate_curve(grp_s["layer"].to_numpy(), grp_s["spearman"].to_numpy())
                for d_val, val in zip(NORM_DEPTH_GRID, interp):
                    curve_rows.append({"model_key": mk, "metric": f"probe_{tr}_to_{te}_spearman", "d_norm": d_val, "value": val})
        if "rsa" in art:
            for comp, grp in art["rsa"].groupby("comparison"):
                grp_s = grp.sort_values("layer")
                interp = interpolate_curve(grp_s["layer"].to_numpy(), grp_s["partial_rho"].to_numpy())
                for d_val, val in zip(NORM_DEPTH_GRID, interp):
                    curve_rows.append({"model_key": mk, "metric": f"rsa_{comp}_partial_rho", "d_norm": d_val, "value": val})
        if "alignment" in art:
            al = art["alignment"].sort_values("layer")
            for col in ("cos_raw_orth_confounds", "cos_haufe_orth_confounds"):
                if col in al.columns:
                    interp = interpolate_curve(al["layer"].to_numpy(), al[col].to_numpy())
                    for d_val, val in zip(NORM_DEPTH_GRID, interp):
                        curve_rows.append({"model_key": mk, "metric": f"align_{col}", "d_norm": d_val, "value": val})

    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(out_dir / "depth_normalized_curves.csv", index=False)

    # Analisi di sensibilità alla dimensionalità delle hidden states (hidden_dim)
    sens_info: dict[str, Any] = {}
    if "hidden_dim" in summary_df.columns and summary_df["hidden_dim"].notna().sum() >= 3:
        valid_s = summary_df.dropna(subset=["hidden_dim"])
        for col in ("probe_audio_to_video_peak_rho", "align_peak_cos_w_orth", "rsa_audio-video_peak_partial_rho"):
            if col in valid_s.columns and valid_s[col].notna().sum() >= 3:
                sens_info[f"spearman_hidden_dim_vs_{col}"] = float(
                    spearmanr(valid_s["hidden_dim"], valid_s[col]).statistic
                )

    hyp_eval = evaluate_hypotheses(summary_df)
    hyp_eval["dimensionality_sensitivity"] = sens_info
    (out_dir / "hypothesis_evaluation.json").write_text(json.dumps(hyp_eval, indent=2), encoding="utf-8")

    # Grafico comparativo delle curve normalizzate
    if not curves_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=200)
        panels = [
            ("probe_audio_to_video_spearman", "Cross-Modal Probe (Audio->Video)"),
            ("rsa_audio-video_partial_rho", "Partial RSA (Audio-Video)"),
            ("align_cos_raw_orth_confounds", "Alignment ortogonale (Audio-Video)"),
        ]
        for ax, (m_name, title) in zip(axes, panels):
            sub = curves_df[curves_df["metric"] == m_name]
            for mk, grp in sub.groupby("model_key"):
                ax.plot(grp["d_norm"], grp["value"], "-o", markersize=3, label=mk)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.set(title=title, xlabel="Profondità relativa d_norm = l / L", ylabel="Valore")
            ax.legend(fontsize=7.5)
        plt.tight_layout()
        plt.savefig(out_dir / "cross_model_depth_curves.png", dpi=200)
        plt.close()

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()