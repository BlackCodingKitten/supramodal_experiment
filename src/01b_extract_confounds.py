from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from tqdm import tqdm

from config import CONFOUNDS_DIAG_PATH, CONFOUNDS_PATH, DATASET_PATH, ROOT


def extract_audio_features(path: Path) -> dict[str, float]:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float64)
    duration = float(len(mono) / sr)
    rms = float(np.sqrt(np.mean(mono ** 2)))
    log_rms = float(np.log(rms + 1e-8))

    # Inviluppo di ampiezza con finestra da 50 ms per stimare modulazione e onset rate
    win = max(1, int(round(0.05 * sr)))
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.convolve(np.abs(mono), kernel, mode="same")
    env_std = float(np.std(env))
    env_norm = (env - env.min()) / (np.ptp(env) + 1e-12)
    peaks, _ = find_peaks(env_norm, prominence=0.15, distance=max(1, int(round(0.15 * sr))))
    onset_rate = float(len(peaks) / max(duration, 1e-6))

    return {
        "audio_duration_s": duration,
        "audio_log_rms": log_rms,
        "audio_env_std": env_std,
        "audio_onset_rate": onset_rate,
    }


def extract_video_features(path: Path) -> dict[str, float]:
    prev_gray: np.ndarray | None = None
    diffs: list[float] = []
    n_frames = 0

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        if fps <= 0:
            raise ValueError(f"FPS non valido: {path}")

        for frame in container.decode(video=0):
            # Downsample leggero per velocità e robustezza al rumore di compressione
            rgb = frame.to_ndarray(format="rgb24")[::4, ::4, :].astype(np.float32)
            gray = rgb.mean(axis=2)
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(gray - prev_gray))))
            prev_gray = gray
            n_frames += 1

    if n_frames == 0:
        raise ValueError(f"Nessun frame decodificabile: {path}")

    duration = float(n_frames / fps)
    motion = np.asarray(diffs, dtype=np.float64) if diffs else np.zeros(1, dtype=np.float64)
    motion_mean = float(np.mean(motion))
    motion_std = float(np.std(motion))
    motion_norm = (motion - motion.min()) / (np.ptp(motion) + 1e-12)
    peaks, _ = find_peaks(motion_norm, prominence=0.15, distance=max(1, int(round(0.15 * fps))))
    motion_peak_rate = float(len(peaks) / max(duration, 1e-6))

    return {
        "video_duration_s": duration,
        "video_fps": fps,
        "video_motion_mean": motion_mean,
        "video_motion_std": motion_std,
        "video_motion_peak_rate": motion_peak_rate,
    }


def main() -> None:
    df = pd.read_csv(DATASET_PATH)
    rows: list[dict[str, Any]] = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Confondenti fisici"):
        rec: dict[str, Any] = {"event_id": row.event_id, "numerosity": int(row.numerosity)}
        try:
            rec.update(extract_audio_features(ROOT / row.audio_path))
        except Exception as exc:
            rec["audio_confound_error"] = f"{type(exc).__name__}: {exc}"

        try:
            rec.update(extract_video_features(ROOT / row.video_path))
        except Exception as exc:
            rec["video_confound_error"] = f"{type(exc).__name__}: {exc}"

        rows.append(rec)

    conf_df = pd.DataFrame(rows)
    conf_df.to_csv(CONFOUNDS_PATH, index=False)

    # Tabella diagnostica: distingue confondenti estrinseci vs variabili cinematiche accoppiate
    feature_meta = [
        ("audio_duration_s", "extrinsic_audio"),
        ("audio_log_rms", "extrinsic_audio"),
        ("audio_env_std", "extrinsic_audio"),
        ("audio_onset_rate", "kinematic_rate_audio"),
        ("video_duration_s", "extrinsic_video"),
        ("video_motion_mean", "extrinsic_video"),
        ("video_motion_std", "extrinsic_video"),
        ("video_motion_peak_rate", "kinematic_rate_video"),
    ]
    diag_rows = []
    for col, role in feature_meta:
        if col not in conf_df.columns:
            continue
        valid = conf_df[["numerosity", col]].dropna()
        res = spearmanr(valid["numerosity"], valid[col])
        diag_rows.append({
            "feature": col,
            "role": role,
            "n_valid": len(valid),
            "spearman_with_numerosity": float(res.statistic),
            "p_value": float(res.pvalue),
        })

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(CONFOUNDS_DIAG_PATH, index=False)
    print(f"Salvati confondenti in {CONFOUNDS_PATH}")
    print(diag_df.to_string(index=False))


if __name__ == "__main__":
    main()