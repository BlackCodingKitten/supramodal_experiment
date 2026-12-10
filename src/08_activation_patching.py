import json
import re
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
    ROOT,
    SEED,
    exact_group_permutations,
    extract_source_groups,
    parse_args,
    require_files,
    set_global_seed,
)
from modeling import inspect_sequence_positions, load_model_and_processor, prepare_inputs


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.full_like(v, np.nan, dtype=np.float64)


def fit_ridge_direction(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y)
    sc: StandardScaler = reg.named_steps["standardscaler"]
    rd: Ridge = reg.named_steps["ridge"]
    return unit_vec(rd.coef_ / sc.scale_)


def orthonormal_basis(vecs: list[np.ndarray]) -> np.ndarray:
    Q, _ = np.linalg.qr(np.column_stack(vecs), mode="reduced")
    return Q


def orthogonal_control_basis(Q_num: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d, r = Q_num.shape
    V = rng.standard_normal((d, r))
    V = V - Q_num @ (Q_num.T @ V)
    Q_ctrl, _ = np.linalg.qr(V, mode="reduced")
    if np.max(np.abs(Q_num.T @ Q_ctrl)) > 1e-10:
        raise RuntimeError("Sottospazio di controllo non ortogonale al sottospazio numerico.")
    return Q_ctrl


def find_decoder_layers(model: nn.Module, expected_blocks: int) -> nn.ModuleList:
    candidates = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) == expected_blocks
    ]
    if len(candidates) == 1:
        return candidates[0][1]
    for name, mod in candidates:
        if "language" in name or "model.layers" in name or name.endswith("layers"):
            return mod
    raise RuntimeError(f"Impossibile identificare i {expected_blocks} blocchi decoder.")


def get_digit_token_map(tokenizer: Any) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for k in range(1, 11):
        ids = tokenizer.encode(str(k), add_special_tokens=False)
        if len(ids) == 1:
            mapping[k] = int(ids[0])
    return mapping


def select_probe_layers(n_states: int) -> list[int]:
    """Seleziona 5 profondità relative rappresentative (escludendo embedding layer 0)."""
    n_blocks = n_states - 1
    fracs = [0.25, 0.50, 0.67, 0.83, 1.0]
    layers = sorted({max(1, min(n_blocks, int(round(f * n_blocks)))) for f in fracs})
    return layers


def build_test_patching_pairs(
    meta: pd.DataFrame,
    test_idx: np.ndarray,
    groups: pd.Series,
    max_pairs_per_fold: int = 24,
    seed: int = SEED,
) -> list[tuple[int, int, int]]:
    """Costruisce triple (src_idx, tgt_idx, matched_donor_idx) esclusivamente nel test fold tra gruppi distinti."""
    rng = np.random.default_rng(seed)
    sub = meta.iloc[test_idx]
    y_sub = sub["numerosity"].to_numpy(dtype=int)
    g_sub = groups.iloc[test_idx].to_numpy()

    triples: list[tuple[int, int, int]] = []
    order = rng.permutation(len(test_idx))
    for i_local in order:
        y_t = y_sub[i_local]
        g_t = g_sub[i_local]
        # Sorgente con numerosità diversa (|y_s - y_t| >= 2) e gruppo distinto
        src_cands = np.where((g_sub != g_t) & (np.abs(y_sub - y_t) >= 2))[0]
        # Donor di controllo con stessa numerosità del target (y_d == y_t) ma gruppo distinto
        donor_cands = np.where((g_sub != g_t) & (y_sub == y_t))[0]
        if len(src_cands) == 0 or len(donor_cands) == 0:
            continue
        s_local = int(rng.choice(src_cands))
        d_local = int(rng.choice(donor_cands))
        triples.append((int(test_idx[s_local]), int(test_idx[i_local]), int(test_idx[d_local])))
        if len(triples) >= max_pairs_per_fold:
            break
    return triples


@torch.inference_mode()
def capture_prefill_activation(
    model: Any,
    inputs: Any,
    decoder_block: nn.Module,
    token_pos: int,
) -> torch.Tensor:
    captured: list[torch.Tensor] = []

    def hook_fn(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        if h.ndim == 3 and h.shape[1] > 1:
            pos = min(token_pos, h.shape[1] - 1)
            captured.append(h[0, pos, :].detach().clone())
        return out

    handle = decoder_block.register_forward_hook(hook_fn)
    try:
        model(**inputs, use_cache=False)
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError("Cattura attivazione sorgente fallita.")
    return captured[0]


@torch.inference_mode()
def run_patched_generation(
    model: Any,
    processor: Any,
    inputs: Any,
    decoder_block: nn.Module | None,
    token_pos: int,
    patched_vec: torch.Tensor | None,
    digit_tokens: dict[int, int],
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    handle = None
    if decoder_block is not None and patched_vec is not None:
        def hook_fn(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            if h.ndim == 3 and h.shape[1] > 1:
                pos = min(token_pos, h.shape[1] - 1)
                h_mod = h.clone()
                h_mod[0, pos, :] = patched_vec.to(device=h.device, dtype=h.dtype)
                return (h_mod, *out[1:]) if isinstance(out, tuple) else h_mod
            return out

        handle = decoder_block.register_forward_hook(hook_fn)

    try:
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    finally:
        if handle is not None:
            handle.remove()

    first_logits = out.scores[0][0].float().cpu()
    full_probs = torch.softmax(first_logits.to(torch.float64), dim=0)
    keys = sorted(digit_tokens.keys())
    digit_probs = np.array([float(full_probs[digit_tokens[k]].item()) for k in keys], dtype=np.float64)
    p_valid = float(np.sum(digit_probs))
    cond_probs = digit_probs / p_valid if p_valid > 1e-12 else np.ones(len(keys)) / len(keys)
    expected_num = float(np.sum(np.array(keys, dtype=np.float64) * cond_probs))

    gen_ids = out.sequences[0, inputs.input_ids.shape[1]:]
    answer = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    pred = int(answer) if re.fullmatch(r"[0-9]+", answer) else None

    return {
        "answer": answer,
        "prediction": pred,
        "valid_response": int(pred is not None),
        "prob_valid_digit": p_valid,
        "expected_num": expected_num,
    }


def compute_patched_vector(
    h_src: torch.Tensor,
    h_tgt: torch.Tensor,
    h_donor: torch.Tensor,
    condition: str,
    Q_num: torch.Tensor,
    Q_ctrl: torch.Tensor,
) -> torch.Tensor | None:
    if condition == "baseline":
        return None
    if condition == "full_activation":
        return h_src
    if condition == "numerical_subspace":
        diff = h_src - h_tgt
        return h_tgt + Q_num @ (Q_num.T @ diff)
    if condition == "orthogonal_control_subspace":
        diff = h_src - h_tgt
        return h_tgt + Q_ctrl @ (Q_ctrl.T @ diff)
    if condition == "shuffled_source_control":
        diff = h_donor - h_tgt
        return h_tgt + Q_num @ (Q_num.T @ diff)
    raise ValueError(f"Condizione patching non riconosciuta: {condition}")


def main() -> None:
    set_global_seed(SEED)
    spec, dirs = parse_args("Cross-Modal Activation Patching multi-posizione e multi-layer")
    hidden_dir = dirs["hidden"]
    out_dir = dirs["patching"]
    require_files([hidden_dir / "metadata.csv", hidden_dir / "audio.npy", hidden_dir / "video.npy"], "03_extract_hidden_states.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(hidden_dir / "metadata.csv")
    states = {m: np.asarray(np.load(hidden_dir / f"{m}.npy"), dtype=np.float64) for m in MODALITIES}
    _, n_states, hidden_dim = states["audio"].shape
    alpha_ridge = float(hidden_dim)

    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = extract_source_groups(meta)
    splits = list(GroupKFold(n_splits=N_SPLITS).split(meta, y, groups))
    probe_layers = select_probe_layers(n_states)

    # Pre-calcola sottospazi numerici e ortogonali di controllo strictly out-of-fold
    fold_subspaces: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for f_idx, (train_idx, _) in enumerate(splits):
        for l in probe_layers:
            wa = fit_ridge_direction(states["audio"][train_idx, l, :], y[train_idx], alpha_ridge)
            wv = fit_ridge_direction(states["video"][train_idx, l, :], y[train_idx], alpha_ridge)
            Q_num = orthonormal_basis([wa, wv])
            Q_ctrl = orthogonal_control_basis(Q_num, SEED + f_idx * 100 + l)
            fold_subspaces[(f_idx, l)] = (Q_num, Q_ctrl)

    model, processor, device, dtype = load_model_and_processor(spec)
    decoder_layers = find_decoder_layers(model, expected_blocks=n_states - 1)
    digit_tokens = get_digit_token_map(processor.tokenizer)

    transfers = [
        ("audio->video", "audio", "video"),
        ("video->audio", "video", "audio"),
        ("audio->audio", "audio", "audio"),
        ("video->video", "video", "video"),
    ]
    positions = ["media_end", "post_media_prompt", "last_prefill"]
    conditions = [
        "baseline",
        "full_activation",
        "numerical_subspace",
        "orthogonal_control_subspace",
        "shuffled_source_control",
    ]

    records = []
    for f_idx, (_, test_idx) in enumerate(tqdm(splits, desc=f"Patching ({spec.key})", unit="fold")):
        triples = build_test_patching_pairs(meta, test_idx, groups, max_pairs_per_fold=20, seed=SEED + f_idx)
        for src_idx, tgt_idx, donor_idx in triples:
            row_s, row_t, row_d = meta.iloc[src_idx], meta.iloc[tgt_idx], meta.iloc[donor_idx]
            y_src, y_tgt = int(row_s["numerosity"]), int(row_t["numerosity"])

            # Prepara gli input una volta per stimolo
            inps = {}
            pos_maps = {}
            for tag, r in [("src", row_s), ("tgt", row_t), ("donor", row_d)]:
                for m in MODALITIES:
                    inp = prepare_inputs(processor, ROOT / r[f"{m}_path"], m, spec, device, dtype)
                    inps[(tag, m)] = inp
                    pos_maps[(tag, m)] = inspect_sequence_positions(processor, inp)

            for tr_name, m_src, m_tgt in transfers:
                base_out = run_patched_generation(
                    model, processor, inps[("tgt", m_tgt)], None, 0, None, digit_tokens
                )
                for l in probe_layers:
                    block = decoder_layers[l - 1]
                    Q_num_np, Q_ctrl_np = fold_subspaces[(f_idx, l)]
                    Q_num_t = torch.from_numpy(Q_num_np).to(device=device, dtype=torch.float32)
                    Q_ctrl_t = torch.from_numpy(Q_ctrl_np).to(device=device, dtype=torch.float32)

                    for pos_name in positions:
                        pos_s = pos_maps[("src", m_src)][f"{pos_name}_idx"]
                        pos_t = pos_maps[("tgt", m_tgt)][f"{pos_name}_idx"]
                        pos_d = pos_maps[("donor", m_src)][f"{pos_name}_idx"]

                        h_s = capture_prefill_activation(model, inps[("src", m_src)], block, pos_s).float()
                        h_t = capture_prefill_activation(model, inps[("tgt", m_tgt)], block, pos_t).float()
                        h_d = capture_prefill_activation(model, inps[("donor", m_src)], block, pos_d).float()

                        for cond in conditions:
                            if cond == "baseline":
                                res = base_out
                            else:
                                h_patch = compute_patched_vector(h_s, h_t, h_d, cond, Q_num_t, Q_ctrl_t)
                                res = run_patched_generation(
                                    model, processor, inps[("tgt", m_tgt)], block, pos_t, h_patch, digit_tokens
                                )

                            delta_target = float(y_src - y_tgt)
                            shift = float(res["expected_num"] - base_out["expected_num"])
                            nti = shift / delta_target if abs(delta_target) > 0 else np.nan
                            flip_ok = int(np.sign(shift) == np.sign(delta_target)) if abs(shift) > 1e-4 else 0

                            records.append({
                                "fold": f_idx,
                                "transfer": tr_name,
                                "src_modality": m_src,
                                "tgt_modality": m_tgt,
                                "layer": l,
                                "d_norm": float(l) / float(n_states - 1),
                                "position": pos_name,
                                "condition": cond,
                                "src_event_id": row_s["event_id"],
                                "tgt_event_id": row_t["event_id"],
                                "y_src": y_src,
                                "y_tgt": y_tgt,
                                "base_expected_num": base_out["expected_num"],
                                "patched_expected_num": res["expected_num"],
                                "shift": shift,
                                "normalized_transfer_index": nti,
                                "directional_flip": flip_ok,
                                "valid_response": res["valid_response"],
                                "prob_valid_digit": res["prob_valid_digit"],
                            })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "patching_trials.csv", index=False)

    # Sintesi statistica con cluster bootstrap CI sul gruppo target e test di permutazione sul segno del trasferimento
    summary_rows = []
    rng = np.random.default_rng(SEED)
    for (tr_name, l, d_norm, pos_name, cond), grp in df.groupby(["transfer", "layer", "d_norm", "position", "condition"]):
        ntis = grp["normalized_transfer_index"].to_numpy(dtype=np.float64)
        obs_nti = float(np.nanmean(ntis))
        t_groups = grp["tgt_event_id"].astype(str).str.replace(r"\.\d+$", "", regex=True).to_numpy()
        uniq_g, inv = np.unique(t_groups, return_inverse=True)
        g_idx = [np.where(inv == g)[0] for g in range(len(uniq_g))]

        boot_nti = np.empty(min(N_BOOT, 1000), dtype=np.float64)
        for b in range(len(boot_nti)):
            s = rng.integers(0, len(uniq_g), size=len(uniq_g))
            idx = np.concatenate([g_idx[g] for g in s])
            boot_nti[b] = np.nanmean(ntis[idx])

        # Permutazione di segno a livello di gruppo target sotto H0: E[NTI] = 0
        null_nti = np.empty(min(N_PERM, 1000), dtype=np.float64)
        for b in range(len(null_nti)):
            signs = rng.choice([-1.0, 1.0], size=len(uniq_g))
            null_nti[b] = np.nanmean(ntis * signs[inv])
        p_val = float((1.0 + np.sum(np.abs(null_nti) >= abs(obs_nti))) / (len(null_nti) + 1.0))

        summary_rows.append({
            "transfer": tr_name,
            "layer": int(l),
            "d_norm": float(d_norm),
            "position": pos_name,
            "condition": cond,
            "n_trials": len(grp),
            "mean_nti": obs_nti,
            "nti_ci_low": float(np.nanpercentile(boot_nti, 2.5)),
            "nti_ci_high": float(np.nanpercentile(boot_nti, 97.5)),
            "directional_flip_rate": float(grp["directional_flip"].mean()),
            "valid_response_rate": float(grp["valid_response"].mean()),
            "mean_prob_valid_digit": float(grp["prob_valid_digit"].mean()),
            "p_raw": p_val,
        })

    summary = pd.DataFrame(summary_rows)
    ctrl = summary[summary["condition"] == "orthogonal_control_subspace"].set_index(["transfer", "layer", "position"])["mean_nti"]
    summary["specificity_vs_orthogonal"] = [
        r["mean_nti"] - float(ctrl.loc[(r["transfer"], r["layer"], r["position"])])
        for _, r in summary.iterrows()
    ]
    summary.to_csv(out_dir / "summary.csv", index=False)

    # Figura comparativa tra posizioni (media_end vs post_media_prompt vs last_prefill)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200, sharey=True)
    for ax, pos_name in zip(axes, positions):
        sub = summary[(summary["position"] == pos_name) & (summary["condition"] == "numerical_subspace")]
        for tr_name in ["audio->video", "video->audio", "audio->audio", "video->video"]:
            t_sub = sub[sub["transfer"] == tr_name].sort_values("d_norm")
            ax.plot(t_sub["d_norm"], t_sub["mean_nti"], "-o", markersize=4, label=tr_name)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(title=f"Posizione: {pos_name}", xlabel="Profondità relativa d_norm", ylabel="Normalized Transfer Index")
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "patching_positions.png", dpi=200)
    plt.close()

    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": spec.key,
                "dataset": str(dirs["dataset_name"]),
                "probe_layers": probe_layers,
                "positions_tested": positions,
                "conditions": conditions,
                "transfers": [t[0] for t in transfers],
                "subspace_rank": 2,
                "validation": "5-fold GroupKFold out-of-sample subspaces & distinct test source-groups",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary[summary["condition"] == "numerical_subspace"].head(12).to_string(index=False))


if __name__ == "__main__":
    main()