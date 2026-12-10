import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src" if (ROOT_DIR / "src").exists() else ROOT_DIR
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config  # noqa: E402
probe_mod = importlib.import_module("04_linear_probe")
rsa_mod = importlib.import_module("05_rsa")
align_mod = importlib.import_module("06_probe_alignment")
steer_mod = importlib.import_module("07_causal_steering")
patch_mod = importlib.import_module("08_activation_patching")
synth_mod = importlib.import_module("09_build_synthetic_dataset")


def _make_synthetic_study_data(n_groups: int = 30, hidden_dim: int = 24, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = []
    # Crea gruppi di dimensioni miste (alcuni singoli, alcuni doppi)
    for g in range(n_groups):
        n_clips = 2 if g < 5 else 1
        y_val = int(rng.integers(1, 11))
        dur = float(rng.choice([2.0, 4.0, 6.0, 8.0]))
        for c in range(n_clips):
            rows.append({
                "event_id": f"ev_{g:03d}.{c}",
                "source_group": f"ev_{g:03d}",
                "numerosity": y_val,
                "audio_tokens": int(20 + 4 * dur),
                "video_tokens": int(30 + 8 * dur),
                "audio_duration_s": dur,
                "video_duration_s": dur,
                "audio_log_rms": float(rng.normal(-1.5, 0.3)),
                "audio_env_std": float(rng.uniform(0.05, 0.2)),
                "video_motion_mean": float(rng.uniform(1.0, 5.0)),
                "video_motion_std": float(rng.uniform(0.5, 2.0)),
            })
    meta = pd.DataFrame(rows)
    n_samples = len(meta)
    y = meta["numerosity"].to_numpy(dtype=np.float64)

    # Direzione numerica supramodale latente condivisa tra audio e video
    u_true = rng.standard_normal(hidden_dim)
    u_true /= np.linalg.norm(u_true)

    X_a = rng.normal(0.0, 0.6, size=(n_samples, hidden_dim)) + 0.8 * y[:, None] * u_true[None, :]
    X_v = rng.normal(0.0, 0.6, size=(n_samples, hidden_dim)) + 0.8 * y[:, None] * u_true[None, :]
    return meta, X_a, X_v, u_true


def test_exact_group_permutations_preserves_marginal_and_groups():
    meta, _, _, _ = _make_synthetic_study_data(n_groups=30)
    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = config.extract_source_groups(meta)
    perms = config.exact_group_permutations(groups, y, n_perm=50, seed=123)

    assert perms.shape == (len(y), 50)
    y_sorted = np.sort(y)
    for b in range(perms.shape[1]):
        # 1. Nessun campionamento con reinserimento: distribuzione marginale identica
        np.testing.assert_array_equal(np.sort(perms[:, b]), y_sorted)
        # 2. Costanza interna dei campioni appartenenti allo stesso source_group
        df_chk = pd.DataFrame({"g": groups, "yp": perms[:, b]})
        assert (df_chk.groupby("g")["yp"].nunique() == 1).all()


def test_nested_cv_no_leakage_and_haufe_pattern():
    meta, X_a, X_v, u_true = _make_synthetic_study_data(n_groups=30, hidden_dim=16)
    y = meta["numerosity"].to_numpy(dtype=np.float64)
    groups = config.extract_source_groups(meta)
    splits = list(probe_mod.GroupKFold(n_splits=5).split(meta, y, groups))
    alpha_grid = np.logspace(-2, 3, 8)

    # Verifica che Nested CV non tocchi i fold di test e produca predizioni deterministe
    alpha_1 = probe_mod.select_alpha_nested_cv(X_a[splits[0][0]], y[splits[0][0]], groups.to_numpy()[splits[0][0]], alpha_grid)
    alpha_2 = probe_mod.select_alpha_nested_cv(X_a[splits[0][0]], y[splits[0][0]], groups.to_numpy()[splits[0][0]], alpha_grid)
    assert alpha_1 == alpha_2
    assert alpha_1 in alpha_grid

    # Verifica trasformazione di Haufe: recupera la direzione generativa latente u_true
    P_w, P_h, _ = align_mod.compute_ridge_and_haufe_projectors(X_a, y, groups.to_numpy(), splits, alpha_grid)
    tr0 = splits[0][0]
    yc0 = y[tr0] - y[tr0].mean()
    a_hat = align_mod.unit_vec(P_h[0, :, : len(tr0)] @ yc0)
    assert abs(float(np.dot(a_hat, u_true))) > 0.85


def test_qr_orthogonal_control_and_subspace_patching():
    rng = np.random.default_rng(7)
    d = 20
    u_a = steer_mod.unit_vec(rng.standard_normal(d))
    u_v = steer_mod.unit_vec(rng.standard_normal(d))
    u_tok = steer_mod.unit_vec(rng.standard_normal(d))

    u_ctrl = steer_mod.exact_qr_orthogonal_control([u_a, u_v, u_tok], seed=99)
    assert abs(float(u_ctrl @ u_a)) < 1e-12
    assert abs(float(u_ctrl @ u_v)) < 1e-12
    assert abs(float(u_ctrl @ u_tok)) < 1e-12
    assert abs(np.linalg.norm(u_ctrl) - 1.0) < 1e-12

    # Verifica meccanica di activation patching sul sottospazio numerico
    import torch

    Q_num = torch.from_numpy(patch_mod.orthonormal_basis([u_a, u_v])).float()
    Q_ctrl = torch.from_numpy(patch_mod.orthogonal_control_basis(Q_num.numpy(), seed=11)).float()
    h_src = torch.randn(d)
    h_tgt = torch.randn(d)
    h_donor = torch.randn(d)

    h_patched = patch_mod.compute_patched_vector(h_src, h_tgt, h_donor, "numerical_subspace", Q_num, Q_ctrl)
    # La componente ortogonale al sottospazio numerico deve restare identica a h_tgt
    P_orth = torch.eye(d) - Q_num @ Q_num.T
    assert torch.allclose(P_orth @ h_patched, P_orth @ h_tgt, atol=1e-5)
    # La componente nel sottospazio numerico deve coincidere con h_src
    assert torch.allclose(Q_num.T @ h_patched, Q_num.T @ h_src, atol=1e-5)


def test_rdm_symmetry_and_synthetic_nyquist_sampling(tmp_path):
    meta, X_a, _, _ = _make_synthetic_study_data(n_groups=20, hidden_dim=12)
    rdms, _ = rsa_mod.build_theoretical_rdms(meta, tmp_path / "missing_conf.csv")
    for name, mat in rdms.items():
        assert mat.shape == (len(meta), len(meta))
        np.testing.assert_allclose(mat, mat.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-12)

    # Verifica che gli eventi sintetici con frequenza sicura preservino esattamente N dopo campionamento 8 FPS
    onsets, cv, nyq_ok = synth_mod.generate_event_onsets(4, 6.0, "isochronous", np.random.default_rng(42))
    assert nyq_ok is True
    assert abs(cv) < 1e-12
    chk = synth_mod.verify_model_frame_sampling(onsets, synth_mod.MIN_PULSE_DURATION_S, 6.0)
    assert chk["sampling_preserves_count"] is True
    assert chk["effective_sampled_clusters"] == 4