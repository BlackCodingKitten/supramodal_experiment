import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import SEED, SYNTH_CONFOUNDS_PATH, SYNTH_DATASET_DIR, SYNTH_DATASET_PATH, VIDEO_PARAMS, set_global_seed

SAMPLE_RATE = 16000
VIDEO_FPS = 24.0
VIDEO_W = 224
VIDEO_H = 224
MODEL_TARGET_FPS = float(VIDEO_PARAMS["fps"])  # 8.0 FPS -> 125 ms per frame
MIN_PULSE_DURATION_S = 0.25  # >= 2 frame campionati a 8 FPS
MIN_GAP_DURATION_S = 0.125   # >= 1 frame off campionato a 8 FPS
MIN_IOI_SAFE_S = MIN_PULSE_DURATION_S + MIN_GAP_DURATION_S  # 0.375 s -> f_max = 2.67 Hz

FAMILIES = {
    "family_a_harmonic_circle": {"fold": 0, "timbre": "harmonic_chord", "shape": "expanding_circle"},
    "family_b_percussive_square": {"fold": 1, "timbre": "percussive_bandpass", "shape": "translating_square"},
    "family_c_fm_grid": {"fold": 2, "timbre": "fm_chirp", "shape": "grid_flash"},
}


def generate_event_onsets(
    numerosity: int,
    duration_s: float,
    rhythm_mode: str,
    rng: np.random.Generator,
    pulse_dur_s: float = MIN_PULSE_DURATION_S,
) -> tuple[np.ndarray, float, bool]:
    """Genera timestamp di onset garantendo separazione temporale compatibile con il campionamento 8 FPS."""
    margin = 0.15
    usable_span = duration_s - 2.0 * margin - pulse_dur_s
    if numerosity == 1:
        onsets = np.array([margin + 0.5 * usable_span], dtype=np.float64)
        return onsets, 0.0, True

    min_step = MIN_IOI_SAFE_S
    nyquist_ok = usable_span >= (numerosity - 1) * min_step

    if not nyquist_ok:
        # Adatta pulse_dur mantenendo la massima separazione possibile e marca nyquist_feasible=False
        step = max((duration_s - 0.10) / numerosity, 0.05)
        onsets = 0.05 + np.arange(numerosity, dtype=np.float64) * step
        iois = np.diff(onsets)
        cv = float(np.std(iois) / np.mean(iois)) if np.mean(iois) > 0 else 0.0
        return onsets, cv, False

    slack = usable_span - (numerosity - 1) * min_step
    if rhythm_mode == "isochronous":
        gaps = np.full(numerosity - 1, usable_span / (numerosity - 1), dtype=np.float64)
    elif rhythm_mode == "jittered":
        weights = rng.uniform(0.5, 1.5, size=numerosity - 1)
        gaps = min_step + slack * (weights / np.sum(weights))
    elif rhythm_mode == "bursty":
        weights = rng.exponential(scale=1.0, size=numerosity - 1)
        gaps = min_step + slack * (weights / np.sum(weights))
    else:
        raise ValueError(f"Modalità ritmo sconosciuta: {rhythm_mode}")

    start_offset = margin + rng.uniform(0.0, 0.05)
    onsets = np.concatenate([[start_offset], start_offset + np.cumsum(gaps)])
    iois = np.diff(onsets)
    cv = float(np.std(iois) / np.mean(iois)) if np.mean(iois) > 0 else 0.0
    return onsets, cv, True


def verify_model_frame_sampling(
    onsets: np.ndarray,
    pulse_dur_s: float,
    duration_s: float,
    raw_fps: float = VIDEO_FPS,
    target_fps: float = MODEL_TARGET_FPS,
    max_frames: int = int(VIDEO_PARAMS["max_frames"]),
) -> dict[str, Any]:
    """Simula esattamente decode_video_pyav (np.linspace) per verificare che nessun evento venga perso."""
    total_raw_frames = max(1, int(round(duration_s * raw_fps)))
    count = int(np.clip(round(duration_s * target_fps), 1, min(total_raw_frames, max_frames)))
    sampled_indices = np.linspace(0, total_raw_frames - 1, count, dtype=int)
    sampled_times = sampled_indices / raw_fps

    active_mask = np.zeros(len(sampled_times), dtype=bool)
    events_detected = 0
    for t0 in onsets:
        ev_frames = (sampled_times >= t0) & (sampled_times <= t0 + pulse_dur_s)
        if np.any(ev_frames):
            events_detected += 1
        active_mask |= ev_frames

    # Conta componenti connesse di frame attivi (run di True separati da almeno un False)
    padded = np.concatenate([[False], active_mask, [False]])
    effective_clusters = int(np.sum(padded[1:] & ~padded[:-1]))

    return {
        "sampled_frame_count": count,
        "events_detected_in_frames": events_detected,
        "effective_sampled_clusters": effective_clusters,
        "sampling_preserves_count": bool(effective_clusters == len(onsets)),
    }


def synthesize_audio_and_video(
    spec_row: dict[str, Any],
    onsets: np.ndarray,
    audio_path: Path,
    video_path: Path,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Sintetizza la coppia audio (.wav) e video (.mp4) sincronizzata e restituisce i confondenti fisici."""
    import av
    import soundfile as sf

    duration_s = float(spec_row["duration_s"])
    pulse_dur_s = float(spec_row["pulse_dur_s"])
    family = str(spec_row["stimulus_family"])
    f0 = float(spec_row["carrier_hz"])
    gain = float(spec_row["acoustic_gain"])
    contrast = float(spec_row["visual_contrast"])
    size_px = int(spec_row["object_size_px"])
    pos_x = float(spec_row["pos_x_norm"])
    pos_y = float(spec_row["pos_y_norm"])

    # 1. Sintesi Audio
    n_audio = int(round(duration_s * SAMPLE_RATE))
    t_aud = np.arange(n_audio, dtype=np.float32) / SAMPLE_RATE
    wav = rng.normal(0.0, 0.003, size=n_audio).astype(np.float32)  # leggerissimo rumore di fondo

    for idx_ev, t0 in enumerate(onsets):
        s0 = int(round(t0 * SAMPLE_RATE))
        s1 = min(n_audio, int(round((t0 + pulse_dur_s) * SAMPLE_RATE)))
        if s1 <= s0:
            continue
        t_loc = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
        dur_loc = max(float(t_loc[-1]), 1e-4)
        env = np.sin(np.pi * np.clip(t_loc / dur_loc, 0.0, 1.0)) ** 2

        if family == "family_a_harmonic_circle":
            sig = (
                0.65 * np.sin(2.0 * np.pi * f0 * t_loc)
                + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t_loc)
                + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t_loc)
            )
        elif family == "family_b_percussive_square":
            noise = rng.normal(0.0, 1.0, size=len(t_loc)).astype(np.float32)
            carrier = np.sin(2.0 * np.pi * f0 * t_loc)
            sig = (0.5 * carrier + 0.5 * noise) * np.exp(-8.0 * t_loc)
        else:
            f_sweep = f0 * (1.0 + 0.4 * (t_loc / dur_loc) + 0.05 * (idx_ev % 3))
            sig = np.sin(2.0 * np.pi * f_sweep * t_loc)

        wav[s0:s1] += (gain * env * sig).astype(np.float32)

    wav = np.clip(wav, -0.98, 0.98)
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(audio_path), wav, SAMPLE_RATE, subtype="PCM_16")

    # Calcola statistiche acustiche
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    win = int(0.05 * SAMPLE_RATE)
    env_blocks = [np.sqrt(np.mean(wav[i : i + win] ** 2)) for i in range(0, max(1, len(wav) - win), win)]
    audio_log_rms = float(np.log(max(rms, 1e-8)))
    audio_env_std = float(np.std(env_blocks)) if env_blocks else 0.0

    # 2. Sintesi Video
    n_frames = max(1, int(round(duration_s * VIDEO_FPS)))
    bg_val = 128.0
    fg_val = float(np.clip(bg_val + contrast * 115.0, 10.0, 245.0))
    yy, xx = np.ogrid[:VIDEO_H, :VIDEO_W]

    video_path.parent.mkdir(parents=True, exist_ok=True)
    prev_frame: np.ndarray | None = None
    motion_diffs: list[float] = []

    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=int(VIDEO_FPS))
        stream.width = VIDEO_W
        stream.height = VIDEO_H
        stream.pix_fmt = "yuv420p"

        for f_idx in range(n_frames):
            t_cur = f_idx / VIDEO_FPS
            frame = np.full((VIDEO_H, VIDEO_W, 3), bg_val, dtype=np.float32)

            active_ev = None
            ev_phase = 0.0
            for idx_ev, t0 in enumerate(onsets):
                if t0 <= t_cur <= t0 + pulse_dur_s:
                    active_ev = idx_ev
                    ev_phase = (t_cur - t0) / max(pulse_dur_s, 1e-6)
                    break

            if active_ev is not None:
                if family == "family_a_harmonic_circle":
                    cx = int(pos_x * VIDEO_W)
                    cy = int(pos_y * VIDEO_H)
                    rad = size_px * (0.7 + 0.3 * np.sin(np.pi * ev_phase))
                    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
                    frame[mask] = fg_val
                elif family == "family_b_percussive_square":
                    cx = int(np.clip(pos_x * VIDEO_W + (ev_phase - 0.5) * 32.0, size_px, VIDEO_W - size_px))
                    cy = int(pos_y * VIDEO_H)
                    frame[max(0, cy - size_px) : min(VIDEO_H, cy + size_px), max(0, cx - size_px) : min(VIDEO_W, cx + size_px)] = fg_val
                else:
                    # Griglia spaziale: la posizione varia deterministicamente con l'indice dell'evento
                    gx = int((0.22 + 0.28 * (active_ev % 3)) * VIDEO_W)
                    gy = int((0.25 + 0.25 * ((active_ev // 3) % 3)) * VIDEO_H)
                    mask = (np.abs(xx - gx) <= size_px) & (np.abs(yy - gy) <= size_px)
                    frame[mask] = fg_val

            frame_u8 = np.clip(frame, 0, 255).astype(np.uint8)
            if prev_frame is not None:
                motion_diffs.append(float(np.mean(np.abs(frame_u8.astype(np.float32) - prev_frame))))
            prev_frame = frame_u8.astype(np.float32)

            av_frame = av.VideoFrame.from_ndarray(frame_u8, format="rgb24")
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    return {
        "audio_duration_s": duration_s,
        "video_duration_s": duration_s,
        "audio_log_rms": audio_log_rms,
        "audio_env_std": audio_env_std,
        "video_motion_mean": float(np.mean(motion_diffs)) if motion_diffs else 0.0,
        "video_motion_std": float(np.std(motion_diffs)) if motion_diffs else 0.0,
    }


def build_design_table(seed: int = SEED) -> list[dict[str, Any]]:
    """Costruisce la tabella fattoriale (1.200 coppie) + 5 manipolazioni ortogonali complementari."""
    rng = np.random.default_rng(seed)
    specs: list[dict[str, Any]] = []

    # 1. Struttura fattoriale: N in 1..10, D in {2, 4, 6, 8}s, 3 famiglie, 10 ripetizioni = 1.200 coppie
    for family, fam_meta in FAMILIES.items():
        for n in range(1, 11):
            for dur in (2.0, 4.0, 6.0, 8.0):
                for rep in range(10):
                    rhythm = ["isochronous", "jittered", "bursty"][rep % 3] if n > 1 else "isochronous"
                    pulse_dur = MIN_PULSE_DURATION_S if (n / dur) <= 2.5 else max(0.125, (dur - 0.1) / (2.0 * n))
                    onsets, ioi_cv, nyquist_ok = generate_event_onsets(n, dur, rhythm, rng, pulse_dur_s=pulse_dur)
                    samp_check = verify_model_frame_sampling(onsets, pulse_dur, dur)

                    event_id = f"syn_fac_{fam_meta['fold']}_n{n:02d}_d{int(dur)}s_r{rep:02d}"
                    specs.append({
                        "event_id": event_id,
                        "split_type": "factorial",
                        "manipulation_subset": "factorial_core",
                        "stimulus_family": family,
                        "family_split_fold": fam_meta["fold"],
                        "source_group": f"{family}_n{n}_d{int(dur)}_rep{rep}",
                        "numerosity": n,
                        "duration_s": dur,
                        "event_rate_hz": float(n / dur),
                        "rhythm_mode": rhythm,
                        "ioi_cv": ioi_cv,
                        "rhythmic_regularity": float(1.0 / (1.0 + ioi_cv)),
                        "pulse_dur_s": pulse_dur,
                        "nyquist_feasible": nyquist_ok,
                        **samp_check,
                        "carrier_hz": float(rng.uniform(240.0, 680.0)),
                        "acoustic_gain": float(rng.uniform(0.25, 0.75)),
                        "visual_contrast": float(rng.uniform(0.45, 0.95)),
                        "object_size_px": int(rng.integers(18, 36)),
                        "pos_x_norm": float(rng.uniform(0.25, 0.75)),
                        "pos_y_norm": float(rng.uniform(0.25, 0.75)),
                        "onsets_s": json.dumps([round(float(t), 4) for t in onsets]),
                    })

    # 2. Manipolazioni ortogonali complementari (M1..M5)
    manip_defs = [
        # M1: Stessa durata (6s), diversa numerosità
        ("M1_fixed_duration_varied_n", [(n, 6.0, "jittered") for n in (2, 4, 6, 8, 10)]),
        # M2: Stessa numerosità (4), diversa durata
        ("M2_fixed_n_varied_duration", [(4, d, "jittered") for d in (2.0, 4.0, 6.0, 8.0)]),
        # M3: Uguale frequenza media (1.0 Hz), diversa numerosità e durata
        ("M3_iso_rate_varied_n_dur", [(2, 2.0, "isochronous"), (4, 4.0, "isochronous"), (6, 6.0, "isochronous"), (8, 8.0, "isochronous")]),
        # M4: Stessa numerosità (5) e durata (6s), diverso ritmo
        ("M4_iso_n_dur_varied_rhythm", [(5, 6.0, "isochronous"), (5, 6.0, "jittered"), (5, 6.0, "bursty")]),
    ]
    for m_name, cond_list in manip_defs:
        for family, fam_meta in FAMILIES.items():
            for c_idx, (n, dur, rhythm) in enumerate(cond_list):
                for rep in range(4):
                    onsets, ioi_cv, nyquist_ok = generate_event_onsets(n, dur, rhythm, rng)
                    samp_check = verify_model_frame_sampling(onsets, MIN_PULSE_DURATION_S, dur)
                    event_id = f"syn_{m_name[:2]}_{fam_meta['fold']}_c{c_idx}_r{rep}"
                    specs.append({
                        "event_id": event_id,
                        "split_type": "manipulation",
                        "manipulation_subset": m_name,
                        "stimulus_family": family,
                        "family_split_fold": fam_meta["fold"],
                        "source_group": f"{m_name}_{family}_c{c_idx}_r{rep}",
                        "numerosity": n,
                        "duration_s": dur,
                        "event_rate_hz": float(n / dur),
                        "rhythm_mode": rhythm,
                        "ioi_cv": ioi_cv,
                        "rhythmic_regularity": float(1.0 / (1.0 + ioi_cv)),
                        "pulse_dur_s": MIN_PULSE_DURATION_S,
                        "nyquist_feasible": nyquist_ok,
                        **samp_check,
                        "carrier_hz": float(rng.uniform(260.0, 620.0)),
                        "acoustic_gain": float(rng.uniform(0.30, 0.70)),
                        "visual_contrast": float(rng.uniform(0.50, 0.90)),
                        "object_size_px": int(rng.integers(20, 34)),
                        "pos_x_norm": float(rng.uniform(0.28, 0.72)),
                        "pos_y_norm": float(rng.uniform(0.28, 0.72)),
                        "onsets_s": json.dumps([round(float(t), 4) for t in onsets]),
                    })

    # M5: Stessa numerosità (5) e identica temporizzazione, diverse caratteristiche percettive
    for family, fam_meta in FAMILIES.items():
        base_onsets, ioi_cv, nyquist_ok = generate_event_onsets(5, 6.0, "jittered", rng)
        samp_check = verify_model_frame_sampling(base_onsets, MIN_PULSE_DURATION_S, 6.0)
        for p_variant in range(6):
            event_id = f"syn_M5_{fam_meta['fold']}_v{p_variant}"
            specs.append({
                "event_id": event_id,
                "split_type": "manipulation",
                "manipulation_subset": "M5_iso_timing_varied_perceptual",
                "stimulus_family": family,
                "family_split_fold": fam_meta["fold"],
                "source_group": f"M5_{family}_v{p_variant}",
                "numerosity": 5,
                "duration_s": 6.0,
                "event_rate_hz": float(5.0 / 6.0),
                "rhythm_mode": "jittered",
                "ioi_cv": ioi_cv,
                "rhythmic_regularity": float(1.0 / (1.0 + ioi_cv)),
                "pulse_dur_s": MIN_PULSE_DURATION_S,
                "nyquist_feasible": nyquist_ok,
                **samp_check,
                "carrier_hz": 220.0 + 90.0 * p_variant,
                "acoustic_gain": 0.20 + 0.12 * p_variant,
                "visual_contrast": 0.35 + 0.11 * p_variant,
                "object_size_px": 14 + 4 * p_variant,
                "pos_x_norm": 0.25 + 0.10 * p_variant,
                "pos_y_norm": 0.75 - 0.10 * p_variant,
                "onsets_s": json.dumps([round(float(t), 4) for t in base_onsets]),
            })

    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generatore dataset sintetico controllato Audio-Video")
    parser.add_argument("--dry-run-metadata", action="store_true", help="Genera solo CSV di design/metadati senza renderizzare wav/mp4")
    parser.add_argument("--only-sampling-valid", action="store_true", help="Filtra solo le coppie in cui il campionamento 8 FPS preserva esattamente N")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed deterministico")
    args = parser.parse_args()

    set_global_seed(args.seed)
    SYNTH_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = SYNTH_DATASET_DIR / "audio"
    video_dir = SYNTH_DATASET_DIR / "video"

    specs = build_design_table(seed=args.seed)
    if args.only_sampling_valid:
        specs = [s for s in specs if s["sampling_preserves_count"]]

    rng = np.random.default_rng(args.seed + 99)
    pair_rows, confound_rows = [], []

    for row in specs:
        eid = row["event_id"]
        rel_aud = Path("data/synthetic/audio") / f"{eid}.wav"
        rel_vid = Path("data/synthetic/video") / f"{eid}.mp4"
        onsets = np.array(json.loads(row["onsets_s"]), dtype=np.float64)

        if not args.dry_run_metadata:
            phys = synthesize_audio_and_video(row, onsets, audio_dir / f"{eid}.wav", video_dir / f"{eid}.mp4", rng)
        else:
            # Stima analitica dei confondenti fisici in modalità dry-run
            duty = (row["numerosity"] * row["pulse_dur_s"]) / row["duration_s"]
            rms_est = row["acoustic_gain"] * np.sqrt(0.375 * duty)
            phys = {
                "audio_duration_s": row["duration_s"],
                "video_duration_s": row["duration_s"],
                "audio_log_rms": float(np.log(max(rms_est, 1e-8))),
                "audio_env_std": float(row["acoustic_gain"] * np.sqrt(duty * (1.0 - duty))),
                "video_motion_mean": float(row["visual_contrast"] * duty * 15.0),
                "video_motion_std": float(row["visual_contrast"] * np.sqrt(duty * (1.0 - duty)) * 15.0),
            }

        pair_rows.append({
            "event_id": eid,
            "audio_path": rel_aud.as_posix(),
            "video_path": rel_vid.as_posix(),
            "numerosity": int(row["numerosity"]),
            "source_group": row["source_group"],
            "stimulus_family": row["stimulus_family"],
            "family_split_fold": int(row["family_split_fold"]),
            "split_type": row["split_type"],
            "manipulation_subset": row["manipulation_subset"],
            "sampling_preserves_count": bool(row["sampling_preserves_count"]),
        })
        confound_rows.append({
            "event_id": eid,
            "numerosity": int(row["numerosity"]),
            "event_rate_hz": row["event_rate_hz"],
            "rhythm_mode": row["rhythm_mode"],
            "ioi_cv": row["ioi_cv"],
            "rhythmic_regularity": row["rhythmic_regularity"],
            "visual_contrast": row["visual_contrast"],
            "object_size_px": row["object_size_px"],
            "carrier_hz": row["carrier_hz"],
            "onsets_s": row["onsets_s"],
            **phys,
        })

    pairs_df = pd.DataFrame(pair_rows)
    conf_df = pd.DataFrame(confound_rows)
    pairs_df.to_csv(SYNTH_DATASET_PATH, index=False)
    conf_df.to_csv(SYNTH_CONFOUNDS_PATH, index=False)

    manifest = {
        "n_pairs_total": len(pairs_df),
        "n_factorial": int((pairs_df["split_type"] == "factorial").sum()),
        "n_manipulation": int((pairs_df["split_type"] == "manipulation").sum()),
        "n_sampling_preserved": int(pairs_df["sampling_preserves_count"].sum()),
        "model_target_fps": MODEL_TARGET_FPS,
        "raw_video_fps": VIDEO_FPS,
        "audio_sample_rate": SAMPLE_RATE,
        "families": list(FAMILIES.keys()),
        "dry_run_metadata_only": bool(args.dry_run_metadata),
        "seed": args.seed,
    }
    (SYNTH_DATASET_DIR / "generation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()