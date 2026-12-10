import importlib
import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from config import (
    MODALITIES,
    N_BOOT,
    N_PERM,
    N_SPLITS,
    PROMPT,
    RIDGE_ALPHA_GRID,
    ROOT,
    SEED,
    extract_source_groups,
    orthonormal_span,
    parse_args,
    require_files,
    set_global_seed,
)
from modeling import require_causal_alignment, find_decoder_layers, inspect_sequence_positions, load_model_and_processor, prepare_inputs

_probe_mod = importlib.import_module("04_linear_probe")
select_alpha_nested_cv = _probe_mod.select_alpha_nested_cv


def unit_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.full_like(v, np.nan, dtype=np.float64)


def fit_position_subspace_basis(
    X_aud_tr: np.ndarray,
    X_vid_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alpha_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stima la base ortonormale U_num del sottospazio numerico AV e un sottospazio ortogonale U_ctrl di pari rango."""
    a_aud = select_alpha_nested_cv(X_aud_tr, y_tr, groups_tr, alpha_grid)
    a_vid = select_alpha_nested_cv(X_vid_tr, y_tr, groups_tr, alpha_grid)

    reg_a = make_pipeline(StandardScaler(), Ridge(alpha=a_aud)).fit(X_aud_tr, y_tr)
    wa = unit_vec(
        reg_a.named_steps["ridge"].coef_
        / np.where(reg_a.named_steps["standardscaler"].scale_ > 1e-12, reg_a.named_steps["standardscaler"].scale_, 1.0)
    )

    reg_v = make_pipeline(StandardScaler(), Ridge(alpha=a_vid)).fit(X_vid_tr, y_tr)
    wv = unit_vec(
        reg_v.named_steps["ridge"].coef_
        / np.where(reg_v.named_steps["standardscaler"].scale_ > 1e-12, reg_v.named_steps["standardscaler"].scale_, 1.0)
    )

    U_num = orthonormal_span(np.column_stack([wa, wv]))
    if U_num.shape[1] == 0:
        raise ValueError("Sottospazio numerico degenere")

    rng = np.random.default_rng(SEED + U_num.shape[1])
    rand_mat = rng.standard_normal((X_aud_tr.shape[1], U_num.shape[1]))
    rand_mat = rand_mat - U_num @ (U_num.T @ rand_mat)
    U_ctrl, _ = np.linalg.qr(rand_mat, mode="reduced")
    return U_num, U_ctrl


def get_digit_token_map(tokenizer: Any) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for k in range(1, 11):
        ids = tokenizer.encode(str(k), add_special_tokens=False)
        if len(ids) == 1:
            mapping[k] = int(ids[0])
    if len(mapping) < 9:
        raise RuntimeError(f"Token numerici singoli insufficienti: {mapping}")
    return mapping


def _eval_logits(out: Any, digit_tokens: dict[int, int]) -> float:
    first_logits = out.scores[0][0].float().cpu()
    keys = sorted(digit_tokens.keys())
    selected_logits = torch.tensor([first_logits[digit_tokens[k]] for k in keys], dtype=torch.float64)
    probs = torch.softmax(selected_logits, dim=0).numpy()
    return float(np.sum(np.array(keys, dtype=np.float64) * probs))


@torch.inference_mode()
def capture_donor_activations(
    model: Any,
    inputs: Any,
    decoder_layers: nn.ModuleList,
    target_blocks: list[int],
    token_idx: int,
) -> dict[int, torch.Tensor]:
    captured: dict[int, torch.Tensor] = {}
    handles = []

    for b_idx in target_blocks:
        def make_hook(block_i: int):
            def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, torch.Tensor) and h.ndim == 3 and h.shape[1] > 1:
                    pos = token_idx
                    if not -h.shape[1] <= pos < h.shape[1]:
                        raise IndexError("Posizione hook non valida")
                    captured[block_i] = h[0, pos].detach().clone().cpu()
            return hook
        handles.append(decoder_layers[b_idx].register_forward_hook(make_hook(b_idx)))

    try:
        model(**inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return captured


@torch.inference_mode()
def run_subspace_patch(
    model: Any,
    inputs: Any,
    decoder_block: nn.Module,
    token_idx: int,
    donor_vec_cpu: torch.Tensor,
    U_basis_np: np.ndarray | None,
    digit_tokens: dict[int, int],
) -> float:
    U_cpu = torch.from_numpy(U_basis_np).float() if U_basis_np is not None else None

    def hook_fn(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        if isinstance(h, torch.Tensor) and h.ndim == 3 and h.shape[1] > 1:
            pos = token_idx
            if not -h.shape[1] <= pos < h.shape[1]:
                raise IndexError("Posizione hook non valida")
            patched = h.clone()
            rec_vec = patched[0, pos].float().cpu()
            don_vec = donor_vec_cpu.float()
            delta_sub = U_cpu @ (U_cpu.T @ (don_vec - rec_vec)) if U_cpu is not None else don_vec - rec_vec
            patched[0, pos] = patched[0, pos] + delta_sub.to(device=patched.device, dtype=patched.dtype)
            return (patched, *out[1:]) if isinstance(out, tuple) else patched
        return out

    handle = decoder_block.register_forward_hook(hook_fn)
    try:
        out = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    finally:
        handle.remove()

    return _eval_logits(out, digit_tokens)


def bh_fdr(p_vals: np.ndarray) -> np.ndarray:
    n = len(p_vals)
    order = np.argsort(p_vals)
    ranked = p_vals[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p_vals)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Causal Subspace Activation Patching cross-modale multi-posizione")
    hidden_dir = dirs["hidden"]
    out_dir = dirs["patching"]
    dataset_name = str(dirs["dataset_name"])

    require_files(
        [hidden_dir / "metadata.csv", hidden_dir / "audio.npy", hidden_dir / "video.npy", hidden_dir / "config.json"],
        "03_extract_hidden_states.py",
        check_synthetic_media=(dataset_name == "synthetic"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(hidden_dir / "metadata.csv")
    h_cfg = json.loads((hidden_dir / "config.json").read_text(encoding="utf-8"))
    states_last = {m: np.asarray(np.load(hidden_dir / f"{m}.npy"), dtype=np.float64) for m in MODALITIES}
    _, n_states, hidden_dim = states_last["audio"].shape

    pos_states: dict[str, dict[str, np.ndarray]] = {"last_prefill": states_last}
    for m in MODALITIES:
        pos_file = hidden_dir / f"{m}_positions.npz"
        if pos_file.exists():
            with np.load(pos_file) as z:
                if h_cfg.get("has_media_end_positions") and "media_end" in z and np.isfinite(z["media_end"]).all():
                    pos_states.setdefault("media_end", {})[m] = np.asarray(z["media_end"], dtype=np.float64)
                if h_cfg.get("has_post_media_positions") and "post_media_prompt" in z and np.isfinite(z["post_media_prompt"]).all():
                    pos_states.setdefault("post_media_prompt", {})[m] = np.asarray(z["post_media_prompt"], dtype=np.float64)

    valid_positions = ["last_prefill"]  # altre posizioni richiedono mapping specifico verificato sul modello
    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = extract_source_groups(meta)
    g_arr = groups.to_numpy()
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    alpha_grid = np.unique(np.append(RIDGE_ALPHA_GRID, float(hidden_dim)))

    n_blocks = n_states - 1
    candidate_blocks = sorted(set(np.linspace(0, n_blocks - 2, min(8, n_blocks - 1), dtype=int).tolist()))

    subspaces: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for pos_name in valid_positions:
        for b_idx in candidate_blocks:
            state_idx = b_idx + 1
            for fold_idx, (tr_idx, _) in enumerate(splits):
                U_num, U_ctrl = fit_position_subspace_basis(
                    pos_states[pos_name]["audio"][tr_idx, state_idx, :],
                    pos_states[pos_name]["video"][tr_idx, state_idx, :],
                    y[tr_idx],
                    g_arr[tr_idx],
                    alpha_grid,
                )
                subspaces[(pos_name, b_idx, fold_idx)] = (U_num, U_ctrl)

    model, processor, device, dtype = load_model_and_processor(spec)
    decoder_layers = find_decoder_layers(model, expected_blocks=n_blocks)
    causal_diagnostic = require_causal_alignment(model, processor, spec, device, dtype, decoder_layers, meta.iloc[0], ROOT)
    digit_tokens = get_digit_token_map(processor.tokenizer)

    trial_records = []
    rng = np.random.default_rng(SEED)

    for fold_idx, (_, test_idx) in enumerate(tqdm(splits, desc=f"Patching ({spec.key})", unit="fold")):
        test_sub = meta.iloc[test_idx]
        low_pool = test_sub[test_sub["numerosity"] <= test_sub["numerosity"].quantile(0.35)].index.to_numpy()
        high_pool = test_sub[test_sub["numerosity"] >= test_sub["numerosity"].quantile(0.65)].index.to_numpy()
        if len(low_pool) == 0 or len(high_pool) == 0:
            continue

        n_pairs_fold = min(12, len(low_pool), len(high_pool))
        rec_indices = rng.choice(low_pool, size=n_pairs_fold, replace=False)
        don_indices = rng.choice(high_pool, size=n_pairs_fold, replace=False)

        for r_idx, d_idx in list(zip(rec_indices, don_indices)) + list(zip(don_indices, rec_indices)):
            if groups.iloc[r_idx] == groups.iloc[d_idx]:
                continue
            r_row = meta.iloc[r_idx]
            d_row = meta.iloc[d_idx]
            n_rec = int(r_row["numerosity"])
            n_don = int(d_row["numerosity"])
            if n_don == n_rec:
                continue

            for donor_mod, rec_mod in [("audio", "video"), ("video", "audio"), ("audio", "audio"), ("video", "video")]:
                don_inp = prepare_inputs(processor, ROOT / d_row[f"{donor_mod}_path"], donor_mod, spec, device, dtype)
                rec_inp = prepare_inputs(processor, ROOT / r_row[f"{rec_mod}_path"], rec_mod, spec, device, dtype)

                don_pos = inspect_sequence_positions(processor, don_inp, prompt=PROMPT)
                rec_pos = inspect_sequence_positions(processor, rec_inp, prompt=PROMPT)

                with torch.inference_mode():
                    base_out = model.generate(
                        **rec_inp,
                        max_new_tokens=1,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                base_logit = _eval_logits(base_out, digit_tokens)

                for pos_name in valid_positions:
                    d_tok = -1 if pos_name == "last_prefill" else don_pos.get(f"{pos_name}_idx")
                    r_tok = -1 if pos_name == "last_prefill" else rec_pos.get(f"{pos_name}_idx")
                    if d_tok is None or r_tok is None:
                        continue

                    don_acts = capture_donor_activations(model, don_inp, decoder_layers, candidate_blocks, int(d_tok))
                    for b_idx in candidate_blocks:
                        U_num, U_ctrl = subspaces[(pos_name, b_idx, fold_idx)]
                        num_logit = run_subspace_patch(
                            model, rec_inp, decoder_layers[b_idx], int(r_tok), don_acts[b_idx], U_num, digit_tokens
                        )
                        ctrl_logit = run_subspace_patch(
                            model, rec_inp, decoder_layers[b_idx], int(r_tok), don_acts[b_idx], U_ctrl, digit_tokens
                        )
                        full_logit = run_subspace_patch(model, rec_inp, decoder_layers[b_idx], int(r_tok), don_acts[b_idx], None, digit_tokens)
                        norm_shift_num = (num_logit - base_logit) / float(n_don - n_rec)
                        norm_shift_ctrl = (ctrl_logit - base_logit) / float(n_don - n_rec)

                        trial_records.append({
                            "fold": fold_idx,
                            "direction": f"{donor_mod}_to_{rec_mod}",
                            "position": pos_name,
                            "block": b_idx,
                            "state": b_idx + 1,
                            "recipient_event_id": r_row["event_id"],
                            "donor_event_id": d_row["event_id"],
                            "recipient_group": str(groups.iloc[r_idx]),
                            "donor_group": str(groups.iloc[d_idx]),
                            "n_recipient": n_rec,
                            "n_donor": n_don,
                            "base_expected_num": base_logit,
                            "patched_num_expected": num_logit,
                            "patched_ctrl_expected": ctrl_logit,
                            "patched_full_expected": full_logit,
                            "norm_recovery_full": (full_logit-base_logit)/float(n_don-n_rec),
                            "norm_recovery_num": norm_shift_num,
                            "norm_recovery_ctrl": norm_shift_ctrl,
                            "specificity_diff": norm_shift_num - norm_shift_ctrl,
                        })

    trials_df = pd.DataFrame(trial_records)
    trials_df.to_csv(out_dir / "patching_trials.csv", index=False)

    summary_rows = []
    if not trials_df.empty:
        grp_level = (
            trials_df.groupby(["direction", "position", "block", "state", "recipient_group"], as_index=False)[
                ["norm_recovery_num", "norm_recovery_ctrl", "norm_recovery_full", "specificity_diff"]
            ]
            .mean()
        )
        rng_b = np.random.default_rng(SEED)
        for (direction, pos_name, block, state), sub in grp_level.groupby(["direction", "position", "block", "state"]):
            vals_num = sub["norm_recovery_num"].to_numpy()
            vals_ctrl = sub["norm_recovery_ctrl"].to_numpy()
            vals_spec = sub["specificity_diff"].to_numpy()
            n_g = len(vals_spec)
            boot_spec = np.array([np.mean(vals_spec[rng_b.integers(0, n_g, size=n_g)]) for _ in range(N_BOOT)])
            signs = rng_b.choice([-1.0, 1.0], size=(N_PERM, n_g))
            null_means = np.mean(signs * vals_spec[None, :], axis=1)
            obs_mean = float(np.mean(vals_spec))
            p_raw = float((1.0 + np.sum(null_means >= obs_mean)) / (N_PERM + 1.0))

            summary_rows.append({
                "direction": direction,
                "position": pos_name,
                "block": int(block),
                "state": int(state),
                "n_recipient_groups": int(n_g),
                "mean_recovery_full": float(sub["norm_recovery_full"].mean()),
                "mean_recovery_num": float(np.mean(vals_num)),
                "mean_recovery_ctrl": float(np.mean(vals_ctrl)),
                "mean_specificity_diff": obs_mean,
                "spec_ci_low": float(np.percentile(boot_spec, 2.5)),
                "spec_ci_high": float(np.percentile(boot_spec, 97.5)),
                "p_raw": p_raw,
            })

    metrics_df = pd.DataFrame(summary_rows)
    if not metrics_df.empty:
        # Donor/recipient reuse induces crossed dependence; do not report unvalidated p-values.
        metrics_df["spec_ci_low"] = np.nan
        metrics_df["spec_ci_high"] = np.nan
        metrics_df["p_raw"] = np.nan
        metrics_df["p_fdr_bh"] = np.nan
        metrics_df["p_bonferroni"] = np.nan
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    if not metrics_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
        for (direction, pos_name), sub in metrics_df.groupby(["direction", "position"]):
            sub_s = sub.sort_values("state")
            ax.plot(sub_s["state"], sub_s["mean_specificity_diff"], "-o", label=f"{direction} ({pos_name})")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"Subspace Activation Patching ({spec.key})", xlabel="State index", ylabel="Specificity (Num - Ctrl)")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "patching_effect.png", dpi=200)
        plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": dataset_name,
                "causal_alignment": causal_diagnostic,
                "validated_positions": valid_positions,
                "candidate_blocks": candidate_blocks,
                "statistical_unit": "recipient source_group (cluster-aggregated before bootstrap & sign-flip test)",
                "n_boot": N_BOOT,
                "n_perm": N_PERM,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()