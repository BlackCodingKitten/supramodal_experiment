import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from config import (
    SEED,
    SYNTH_CONFOUNDS_PATH,
    SYNTH_DATASET_DIR,
    SYNTH_DATASET_PATH,
    SYNTH_MANIFEST_PATH,
    VIDEO_PARAMS,
    file_sha256,
    set_global_seed,
)

FAMILIES = [
    {"name": "harmonic_circle", "fold": 0, "f0": 261.63, "shape": "circle", "color": (235, 95, 52)},
    {"name": "percussive_square", "fold": 1, "f0": 440.00, "shape": "square", "color": (52, 152, 219)},
    {"name": "fm_triangle", "fold": 2, "f0": 329.63, "shape": "triangle", "color": (46, 204, 113)},
    {"name": "filtered_diamond", "fold": 3, "f0": 523.25, "shape": "diamond", "color": (155, 89, 182)},
]


def _generate_onsets(
    numerosity: int,
    duration_s: float,
    pulse_dur_s: float,
    min_gap_s: float,
    pattern: str,
    rng: np.random.Generator,
) -> np.ndarray:
    margin = 0.25
    usable = duration_s - 2 * margin - pulse_dur_s
    if numerosity == 1:
        return np.array([duration_s / 2.0 - pulse_dur_s / 2.0])

    step_min = pulse_dur_s + min_gap_s
    if usable < (numerosity - 1) * step_min:
        raise ValueError(f"Durata {duration_s}s insufficiente per {numerosity} eventi senza sovrapposizione.")

    if pattern == "isochronous":
        return np.linspace(margin, margin + usable, numerosity)
    if pattern == "jittered":
        slack = usable - (numerosity - 1) * step_min
        offsets = np.sort(rng.uniform(0.0, slack, size=numerosity))
        return margin + np.arange(numerosity) * step_min + offsets
    split = max(1, numerosity // 2)
    onsets = []
    t = margin
    for k in range(numerosity):
        onsets.append(t)
        gap = min_gap_s * 1.15 if (k + 1 != split) else max(min_gap_s * 2.5, (usable - (numerosity - 1) * step_min) * 0.65)
        t += pulse_dur_s + gap
    onsets_arr = np.array(onsets)
    if onsets_arr[-1] > margin + usable:
        onsets_arr = np.linspace(margin, margin + usable, numerosity)
    return onsets_arr


def _check_sampling_preserves_count(onsets: np.ndarray, pulse_dur_s: float, duration_s: float, target_fps: float) -> bool:
    raw_fps = 24
    n_raw = int(round(duration_s * raw_fps))
    total_frames = int(np.clip(round(duration_s * target_fps), 1, min(n_raw, VIDEO_PARAMS["max_frames"])))
    sample_times = np.linspace(0, n_raw - 1, total_frames, dtype=int) / raw_fps
    active = np.zeros(len(sample_times), dtype=bool)
    for t0 in onsets:
        active |= (sample_times >= t0) & (sample_times <= t0 + pulse_dur_s)
    transitions = np.diff(active.astype(int), prepend=0)
    detected = int(np.sum(transitions == 1))
    return detected == len(onsets)


def _render_audio(path: Path, onsets: np.ndarray, pulse_dur_s: float, duration_s: float, family: dict, sr: int = 16000) -> dict[str, float]:
    n_samples = int(round(duration_s * sr))
    wav = np.zeros(n_samples, dtype=np.float32)
    f0 = float(family["f0"])

    for t0 in onsets:
        i0 = int(round(t0 * sr))
        i1 = min(n_samples, int(round((t0 + pulse_dur_s) * sr)))
        if i1 <= i0:
            continue
        seg_t = np.arange(i1 - i0, dtype=np.float32) / sr
        env = np.sin(np.pi * seg_t / pulse_dur_s) ** 2
        if family["name"] == "harmonic_circle":
            sig = 0.6 * np.sin(2 * np.pi * f0 * seg_t) + 0.3 * np.sin(2 * np.pi * 2 * f0 * seg_t)
        elif family["name"] == "percussive_square":
            sig = np.sign(np.sin(2 * np.pi * f0 * seg_t)) * np.exp(-12.0 * seg_t)
        elif family["name"] == "fm_triangle":
            sig = np.sin(2 * np.pi * f0 * seg_t + 3.0 * np.sin(2 * np.pi * (f0 * 0.5) * seg_t))
        else:
            sig = np.sin(2 * np.pi * f0 * seg_t) + 0.4 * np.sin(2 * np.pi * 1.5 * f0 * seg_t)
        wav[i0:i1] += family.get("gain", 0.35) * env * sig

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr)

    rms = float(np.sqrt(np.mean(wav ** 2)))
    win = int(0.05 * sr)
    framed = np.abs(wav[: (len(wav) // win) * win]).reshape(-1, win).mean(axis=1)
    return {
        "audio_duration_s": float(duration_s),
        "audio_log_rms": float(np.log1p(rms * 1e4)),
        "audio_env_std": float(np.std(framed)),
    }


def _render_video(path: Path, onsets: np.ndarray, pulse_dur_s: float, duration_s: float, family: dict, fps: int = 24, size: int = 128) -> dict[str, float]:
    import av
    n_frames = int(round(duration_s * fps))
    path.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.ogrid[:size, :size]
    cx, cy = family.get("cx", size // 2), family.get("cy", size // 2)
    radius = family.get("radius", size // 4)
    color = np.array(family["color"], dtype=np.uint8)

    gray_frames = []
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = size
        stream.height = size
        stream.pix_fmt = "yuv420p"

        for f_idx in range(n_frames):
            t_cur = f_idx / float(fps)
            img = np.full((size, size, 3), 24, dtype=np.uint8)
            active = any((t_cur >= t0) and (t_cur <= t0 + pulse_dur_s) for t0 in onsets)
            if active:
                if family["shape"] == "circle":
                    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
                elif family["shape"] == "square":
                    mask = (np.abs(xx - cx) <= radius) & (np.abs(yy - cy) <= radius)
                elif family["shape"] == "triangle":
                    mask = (yy >= cy - radius) & (yy <= cy + radius) & (np.abs(xx - cx) <= (yy - (cy - radius)) // 2)
                else:
                    mask = (np.abs(xx - cx) + np.abs(yy - cy)) <= radius
                img[mask] = color

            gray_frames.append(img.astype(np.float32).mean(axis=-1) / 255.0)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    gray_arr = np.stack(gray_frames)
    diffs = np.abs(np.diff(gray_arr, axis=0)).mean(axis=(1, 2))
    return {
        "video_duration_s": float(duration_s),
        "video_motion_mean": float(np.mean(diffs)),
        "video_motion_std": float(np.std(diffs)),
    }


def build_synthetic_dataset(
    n_per_cell: int = 4,
    dry_run_metadata: bool = False,
    seed: int = SEED,
    design: str = "compact",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    target_fps = float(VIDEO_PARAMS["fps"])
    pulse_dur_s = 0.28
    min_gap_s = 0.28

    specs = [
        *[("M1_fixed_dur", n, 4.8, "isochronous") for n in (2, 3, 4, 5, 6)],
        *[("M2_fixed_num", 4, d, "isochronous") for d in (3.2, 4.0, 4.8, 5.6, 6.4)],
        *[("M3_fixed_rate", n, float(n) * 1.15, "isochronous") for n in (2, 3, 4, 5, 6)],
        *[("M4_irregular", n, 5.2, pat) for n in (3, 4, 5) for pat in ("jittered", "bursty")],
    ]

    if n_per_cell < 1:
        raise ValueError("n_per_cell deve essere positivo")
    if design == "factorial":
        specs += [("factorial_core", n, d, pat) for n in range(1,11) for d in (2.,4.,6.,8.)
                  for pat in ("isochronous", "jittered", "bursty")
                  if d - .5 - pulse_dur_s >= (n-1)*(pulse_dur_s+min_gap_s)]
    elif design != "compact":
        raise ValueError(f"Design sconosciuto: {design}")
    dataset_rows = []
    confound_rows = []

    idx_counter = 0
    for subset, numerosity, duration_s, pattern in specs:
        for rep in range(n_per_cell):
            base_seq_id = f"seq_{subset}_n{numerosity}_d{int(duration_s*10)}_{pattern}_{rep:02d}"
            onsets = _generate_onsets(numerosity, duration_s, pulse_dur_s, min_gap_s, pattern, rng)
            # Jitter globale entro margini: repliche temporali distinte, senza cambiare IOI.
            onsets = onsets + rng.uniform(-.08,.08)
            iois = np.diff(onsets)
            ioi_cv = float(np.std(iois) / np.mean(iois)) if len(iois) > 0 and np.mean(iois) > 0 else 0.0
            rhythmic_reg = float(1.0 / (1.0 + ioi_cv))
            preserves = _check_sampling_preserves_count(onsets, pulse_dur_s, duration_s, target_fps)

            fam = FAMILIES[idx_counter % len(FAMILIES)]
            idx_counter += 1

            variants = [fam]
            if subset == "M1_fixed_dur" and rep == 0:
                alt_fam = FAMILIES[(fam["fold"] + 1) % len(FAMILIES)]
                variants.append(alt_fam)

            for v_i, f_spec in enumerate(variants):
                f_spec = dict(f_spec)
                f_spec.update(gain=float(rng.uniform(.18,.65)), f0=float(f_spec["f0"] * rng.uniform(.8,1.2)), cx=int(rng.integers(43,85)), cy=int(rng.integers(43,85)), radius=int(rng.integers(16,30)))
                f_spec["color"] = tuple(int(c * rng.uniform(.6,1.0)) for c in f_spec["color"])
                cur_subset = "M5_cross_family_pair" if v_i > 0 else subset
                event_id = f"synth/{base_seq_id}.{v_i:02d}"
                source_group = f"synth/{base_seq_id}"
                aud_rel = f"data/synthetic/media/{base_seq_id}.{v_i:02d}.wav"
                vid_rel = f"data/synthetic/media/{base_seq_id}.{v_i:02d}.mp4"

                if not preserves:
                    continue
                if not dry_run_metadata:
                    aud_conf = _render_audio(SYNTH_DATASET_DIR.parent.parent / aud_rel, onsets, pulse_dur_s, duration_s, f_spec)
                    vid_conf = _render_video(SYNTH_DATASET_DIR.parent.parent / vid_rel, onsets, pulse_dur_s, duration_s, f_spec)
                else:
                    aud_conf = {"audio_duration_s": duration_s, "audio_log_rms": np.nan, "audio_env_std": np.nan}
                    vid_conf = {"video_duration_s": duration_s, "video_motion_mean": np.nan, "video_motion_std": np.nan}

                dataset_rows.append({
                    "event_id": event_id,
                    "source_group": source_group,
                    "audio_path": aud_rel,
                    "video_path": vid_rel,
                    "numerosity": int(numerosity),
                    "stimulus_family": f_spec["name"],
                    "family_split_fold": int(f_spec["fold"]),
                    "split_type": "family_holdout",
                    "manipulation_subset": cur_subset,
                    "sampling_preserves_count": bool(preserves),
                    "duration_s": duration_s, "event_rate_hz": numerosity / duration_s,
                    "onsets_s": json.dumps(onsets.tolist()), "pulse_dur_s": pulse_dur_s,
                    "acoustic_gain": f_spec["gain"], "carrier_hz": f_spec["f0"],
                    "visual_radius": f_spec["radius"], "visual_x": f_spec["cx"], "visual_y": f_spec["cy"], "visual_color": json.dumps(f_spec["color"]),
                })
                confound_rows.append({
                    "event_id": event_id,
                    "source_group": source_group,
                    "numerosity": int(numerosity),
                    **aud_conf,
                    **vid_conf,
                    "rhythmic_regularity": rhythmic_reg,
                    "ioi_cv": ioi_cv,
                })

    SYNTH_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df_pairs = pd.DataFrame(dataset_rows)
    df_conf = pd.DataFrame(confound_rows)
    df_pairs.to_csv(SYNTH_DATASET_PATH, index=False)
    df_conf.to_csv(SYNTH_CONFOUNDS_PATH, index=False)

    manifest = {
        "dry_run_metadata": bool(dry_run_metadata),
        "n_pairs": int(len(df_pairs)),
        "n_source_groups": int(df_pairs["source_group"].nunique()),
        "families": [f["name"] for f in FAMILIES],
        "target_video_fps": target_fps,
        "design": design, "n_per_cell": n_per_cell, "seed": seed,
        "all_sampling_preserves_count": bool(df_pairs["sampling_preserves_count"].all()),
        "dataset_sha256": file_sha256(SYNTH_DATASET_PATH),
    }
    SYNTH_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset sintetico salvato in {SYNTH_DATASET_PATH} ({len(df_pairs)} coppie, dry_run={dry_run_metadata}).")
    return df_pairs, df_conf


def main() -> None:
    parser = argparse.ArgumentParser(description="Generatore dataset sintetico controllato per disaccoppiare numerosità e confondenti")
    parser.add_argument("--n-per-cell", type=int, default=4, help="Numero di repliche per cella sperimentale (default: 4)")
    parser.add_argument("--design", choices=["compact", "factorial"], default="compact")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run-metadata", action="store_true", help="Genera solo CSV metadati senza renderizzare file audio/video")
    args = parser.parse_args()
    build_synthetic_dataset(n_per_cell=args.n_per_cell, dry_run_metadata=args.dry_run_metadata, seed=args.seed, design=args.design)


if __name__ == "__main__":
    main()