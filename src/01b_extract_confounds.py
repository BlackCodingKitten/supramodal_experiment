from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.signal import find_peaks
from scipy.stats import spearmanr

from config import (
    CONFOUNDS_DIAG_PATH,
    CONFOUNDS_PATH,
    DATASET_PATH,
    ROOT,
    SEED,
    VIDEO_PARAMS,
    extract_source_groups,
    require_files,
    set_global_seed,
)
from modeling import decode_audio_sf, decode_video_pyav


def compute_audio_confounds(audio_path: Path) -> dict[str, float]:
    wav, sr = decode_audio_sf(audio_path)
    duration_s = float(len(wav) / max(sr, 1))
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) > 0 else np.nan
    log_rms = float(np.log1p(max(rms, 0.0) * 1e4)) if np.isfinite(rms) else np.nan

    win = max(1, int(round(0.05 * sr)))
    if len(wav) >= win:
        n_frames = len(wav) // win
        framed = np.abs(wav[: n_frames * win]).reshape(n_frames, win).mean(axis=1)
        env_std = float(np.std(framed))
    else:
        env_std = float(np.std(np.abs(wav))) if len(wav) > 0 else np.nan

    env = framed if len(wav) >= win else np.abs(wav)
    norm = (env - env.min()) / (np.ptp(env) + 1e-12) if len(env) else env
    peaks, _ = find_peaks(norm, prominence=.15, distance=3)
    return {
        "audio_onset_rate": float(len(peaks)/max(duration_s,1e-6)),
        "audio_duration_s": duration_s,
        "audio_log_rms": log_rms,
        "audio_env_std": env_std,
    }


def compute_video_confounds(video_path: Path) -> dict[str, float]:
    frames, meta = decode_video_pyav(video_path, VIDEO_PARAMS)
    duration_s = float(meta["duration"])
    if frames.shape[0] >= 2:
        gray = frames.astype(np.float32).mean(axis=-1) / 255.0
        diffs = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
        motion_mean = float(np.mean(diffs))
        motion_std = float(np.std(diffs))
    else:
        motion_mean = 0.0
        motion_std = 0.0
        diffs = np.zeros(1)

    norm = (diffs - diffs.min()) / (np.ptp(diffs) + 1e-12)
    peaks, _ = find_peaks(norm, prominence=.15)
    return {
        "video_motion_peak_rate": float(len(peaks)/max(duration_s,1e-6)),
        "video_duration_s": duration_s,
        "video_motion_mean": motion_mean,
        "video_motion_std": motion_std,
    }


def extract_confounds(
    dataset_path: Path = DATASET_PATH,
    output_path: Path = CONFOUNDS_PATH,
    diag_path: Path = CONFOUNDS_DIAG_PATH,
) -> pd.DataFrame:
    set_global_seed(SEED)
    require_files([dataset_path], "01_build_dataset.py")
    df = pd.read_csv(dataset_path)
    source_groups = extract_source_groups(df)

    rows = []
    diag_rows = []
    for idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Confounds", unit="pair")):
        rec = {
            "event_id": row.event_id,
            "source_group": source_groups.iloc[idx],
            "numerosity": int(row.numerosity),
            "audio_duration_s": np.nan,
            "audio_log_rms": np.nan,
            "audio_env_std": np.nan,
            "video_duration_s": np.nan,
            "video_motion_mean": np.nan,
            "video_motion_std": np.nan,
        }
        try:
            rec.update(compute_audio_confounds(ROOT / row.audio_path))
        except Exception as exc:
            diag_rows.append({"event_id": row.event_id, "modality": "audio", "error": f"{type(exc).__name__}: {exc}"})

        try:
            rec.update(compute_video_confounds(ROOT / row.video_path))
        except Exception as exc:
            diag_rows.append({"event_id": row.event_id, "modality": "video", "error": f"{type(exc).__name__}: {exc}"})

        rows.append(rec)

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    pd.DataFrame(diag_rows, columns=["event_id","modality","error"]).to_csv(diag_path.with_name("confounds_errors.csv"), index=False)
    diagnostics = []
    for col in out_df.select_dtypes(include="number").columns.drop("numerosity"):
        z = out_df[[col,"numerosity"]].dropna()
        rho = spearmanr(z[col],z.numerosity).statistic if len(z)>2 and z[col].nunique()>1 else np.nan
        diagnostics.append(dict(feature=col,n_valid=len(z),spearman_with_numerosity=rho))
    pd.DataFrame(diagnostics).to_csv(diag_path,index=False)
    print(f"Confondenti salvati in {output_path} ({len(out_df)} righe, {len(diag_rows)} anomalie).")
    return out_df


if __name__ == "__main__":
    extract_confounds()