import importlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

# Garantisce che src/ sia sempre risolto indipendentemente dalla directory di lancio di pytest
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config
import modeling

probe_mod = importlib.import_module("04_linear_probe")
rsa_mod = importlib.import_module("05_rsa")
align_mod = importlib.import_module("06_probe_alignment")
steer_mod = importlib.import_module("07_causal_steering")
patch_mod = importlib.import_module("08_activation_patching")
synth_mod = importlib.import_module("09_build_synthetic_dataset")
cross_mod = importlib.import_module("10_cross_model_analysis")
beh_mod = importlib.import_module("02_run_behavioral")
hid_mod = importlib.import_module("03_extract_hidden_states")


def test_01_all_scripts_importable():
    for mod in (
        config,
        modeling,
        beh_mod,
        hid_mod,
        probe_mod,
        rsa_mod,
        align_mod,
        steer_mod,
        patch_mod,
        synth_mod,
        cross_mod,
    ):
        assert mod is not None


def test_02_04_shared_constants_and_functions():
    for const_name in (
        "RIDGE_ALPHA_GRID",
        "SYNTH_CONFOUNDS_PATH",
        "SYNTH_DATASET_DIR",
        "SYNTH_DATASET_PATH",
        "CROSS_MODEL_DIR",
    ):
        assert hasattr(config, const_name), f"Costante mancante: {const_name}"

    for fn_name in (
        "exact_group_permutations",
        "extract_source_groups",
        "get_prefill_length_col",
        "require_files",
        "set_global_seed",
    ):
        assert hasattr(config, fn_name) and callable(getattr(config, fn_name))


def test_03_function_signatures():
    assert list(inspect.signature(config.exact_group_permutations).parameters.keys()) == [
        "groups",
        "y",
        "n_perm",
        "seed",
    ]
    sig_dirs = inspect.signature(config.get_run_dirs)
    assert "dataset_name" in sig_dirs.parameters
    assert "prefer_existing_pilot" in sig_dirs.parameters


def test_05_06_12_run_dirs_separation_and_pilot_compatibility(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUT_BASE", tmp_path / "output")
    spec = config.MODELS["wemm-2b"]

    dirs_ext = config.get_run_dirs(spec, dataset_name="extremcount")
    dirs_syn = config.get_run_dirs(spec, dataset_name="synthetic")

    assert dirs_ext["out"] != dirs_syn["out"]
    assert "synthetic" in str(dirs_syn["out"])
    assert "synthetic" not in str(dirs_ext["out"])
    for key in (
        "out",
        "hidden",
        "probe",
        "rsa",
        "alignment",
        "steering",
        "patching",
        "confounds_path",
        "dataset_name",
    ):
        assert key in dirs_ext and key in dirs_syn

    pilot_dir = tmp_path / "output" / "pilota"
    pilot_dir.mkdir(parents=True)
    dirs_resolved = config.get_run_dirs(spec, dataset_name="extremcount", prefer_existing_pilot=True)
    assert dirs_resolved["out"] == pilot_dir


def test_07_08_metadata_preservation_in_behavioral_and_hidden(tmp_path):
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    ds_path = tmp_path / "synthetic_count_pairs.csv"

    ds_df = pd.DataFrame({
        "event_id": ["synth/seq_00.00", "synth/seq_01.00"],
        "source_group": ["synth/seq_00", "synth/seq_01"],
        "audio_path": ["data/synthetic/media/a0.wav", "data/synthetic/media/a1.wav"],
        "video_path": ["data/synthetic/media/v0.mp4", "data/synthetic/media/v1.mp4"],
        "numerosity": [3, 5],
        "stimulus_family": ["harmonic_circle", "percussive_square"],
        "family_split_fold": [0, 1],
        "split_type": ["family_holdout", "family_holdout"],
        "manipulation_subset": ["M1_fixed_dur", "M1_fixed_dur"],
        "sampling_preserves_count": [True, True],
    })
    ds_df.to_csv(ds_path, index=False)

    results = []
    for row in ds_df.itertuples(index=False):
        for mod in ("audio", "video"):
            results.append({
                "event_id": row.event_id,
                "modality": mod,
                "path": getattr(row, f"{mod}_path"),
                "numerosity": row.numerosity,
                "answer": str(row.numerosity),
                "prediction": row.numerosity,
                "correct": True,
                "error": None,
                "seconds": 0.1,
            })

    beh_mod.summarize(results, ds_df, out_dir)
    pred_df = pd.read_csv(out_dir / "predictions.csv")
    for col in config.METADATA_EXTRA_COLS:
        assert col in pred_df.columns

    pairs_df = hid_mod.load_pairs(out_dir, dataset_path=ds_path)
    for col in config.METADATA_EXTRA_COLS:
        assert col in pairs_df.columns
    assert len(pairs_df) == 2


def test_09_14_exact_group_permutations_marginal_and_cluster_integrity():
    groups = pd.Series(["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    perms = config.exact_group_permutations(groups, y, n_perm=50, seed=42)

    assert perms.shape == (8, 50)
    for b in range(50):
        np.testing.assert_array_equal(np.sort(perms[:, b]), np.sort(y))
        for start in range(0, 8, 2):
            pair = tuple(perms[start : start + 2, b].tolist())
            assert pair in {(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)}


def test_10_cross_model_analysis_handles_missing_and_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUT_BASE", tmp_path / "output")
    monkeypatch.setattr(cross_mod, "CROSS_MODEL_DIR", tmp_path / "output" / "cross_model_analysis")

    pilot_dir = tmp_path / "output" / "pilota"
    pilot_dir.mkdir(parents=True)
    (pilot_dir / "metrics.json").write_text(
        json.dumps({
            "by_modality": {
                "audio": {"accuracy": 0.25, "mae": 1.8},
                "video": {"accuracy": 0.12, "mae": 2.9},
            },
            "agreement_valid_pairs": 0.2,
            "both_correct_rate": 0.05,
        }),
        encoding="utf-8",
    )

    df_ext = cross_mod.run_cross_model_analysis(dataset_name="extremcount", model_keys=["wemm-2b", "custom_local_model"])
    assert len(df_ext) == 1
    assert df_ext.iloc[0]["model_key"] == "wemm-2b"
    assert np.isclose(df_ext.iloc[0]["audio_accuracy"], 0.25)


def test_11_missing_files_and_dry_run_guard(tmp_path, monkeypatch):
    missing = tmp_path / "non_existent.csv"
    with pytest.raises(FileNotFoundError) as exc_info:
        config.require_files([missing], "01_build_dataset.py")
    assert "01_build_dataset.py" in str(exc_info.value)

    manifest = tmp_path / "synthetic_manifest.json"
    manifest.write_text(json.dumps({"dry_run_metadata": True}), encoding="utf-8")
    dummy_csv = tmp_path / "synthetic_count_pairs.csv"
    dummy_csv.write_text("event_id,audio_path,video_path,numerosity\ns1,a.wav,v.mp4,3\n", encoding="utf-8")
    monkeypatch.setattr(config, "SYNTH_MANIFEST_PATH", manifest)

    with pytest.raises(RuntimeError, match="dry-run-metadata"):
        config.require_files([dummy_csv], "09_build_synthetic_dataset.py", check_synthetic_media=True)


def test_13_nested_cv_haufe_qr_and_sampling_count():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((24, 16))
    groups = np.repeat(np.arange(6), 4)
    y = (X[:, 0] * 2.0) + rng.normal(0, 0.1, size=24)

    alpha = probe_mod.select_alpha_nested_cv(X, y, groups, config.RIDGE_ALPHA_GRID)
    assert alpha in config.RIDGE_ALPHA_GRID

    w = np.zeros(16)
    w[0] = 1.0
    a_haufe = align_mod.haufe_activation_pattern(X, w)
    assert np.isfinite(a_haufe).all()
    assert abs(np.linalg.norm(a_haufe) - 1.0) < 1e-12

    ua = rng.standard_normal(16)
    ua /= np.linalg.norm(ua)
    uv = rng.standard_normal(16)
    uv /= np.linalg.norm(uv)
    u_ctrl = steer_mod.exact_qr_orthogonal_control(ua, uv, seed=99)
    assert abs(float(u_ctrl @ ua)) < 1e-12
    assert abs(float(u_ctrl @ uv)) < 1e-12

    onsets = np.array([0.4, 1.4, 2.4, 3.4])
    assert synth_mod._check_sampling_preserves_count(onsets, pulse_dur_s=0.28, duration_s=4.8, target_fps=8.0)


def test_15_hook_vs_output_hidden_states_and_position_inspection():
    class DummyBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.linear = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * torch.tanh(self.linear(x))

    class DummyCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, n_layers: int = 3):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.layers = nn.ModuleList([DummyBlock(dim) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(dim)

        def generate(
            self,
            input_ids,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_hidden_states=True,
        ):
            h = self.embed(input_ids)
            all_states = [h]
            for idx, layer in enumerate(self.layers):
                h = layer(h)
                all_states.append(self.norm(h) if idx == len(self.layers) - 1 else h)

            class Out:
                hidden_states = (tuple(all_states),)

            return Out()

    class DummyInputs:
        def __init__(self, ids):
            self.input_ids = ids

    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def get_added_vocab(self):
            return {}

    dummy_model = DummyCausalLM()
    dummy_inputs = DummyInputs(torch.tensor([[5, 6, 7, 8, 9]]))

    pos = modeling.inspect_sequence_positions(DummyTokenizer(), dummy_inputs)
    assert pos["media_start_idx"] is None
    assert pos["media_end_idx"] is None
    assert pos["post_media_prompt_idx"] is None
    assert pos["last_prefill_idx"] == 4

    diag = modeling.verify_hook_hidden_state_alignment(dummy_model, dummy_inputs, dummy_model.layers)
    assert diag["intermediate_aligned"] is True
    assert diag["max_abs_diff_intermediate_blocks"] < 1e-6