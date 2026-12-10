import argparse
import hashlib
import json
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Risolve ROOT sia quando config.py risiede in src/ sia quando risiede nella root del progetto
_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parent if _THIS_DIR.name == "src" else _THIS_DIR

# Percorsi dati e modelli (ExtremCountAV default)
RAW_DIR = ROOT / "data" / "raw"
ANNOTATIONS_DIR = RAW_DIR / "annotations"
MEDIA_DIR = RAW_DIR / "media"
DATASET_DIR = ROOT / "data" / "dataset"
DATASET_PATH = DATASET_DIR / "count_pairs.csv"
CONFOUNDS_PATH = DATASET_DIR / "stimulus_confounds.csv"
CONFOUNDS_DIAG_PATH = DATASET_DIR / "confounds_diagnostics.csv"

# Percorsi dataset sintetico controllato
SYNTH_DATASET_DIR = ROOT / "data" / "synthetic"
SYNTH_DATASET_PATH = SYNTH_DATASET_DIR / "synthetic_count_pairs.csv"
SYNTH_CONFOUNDS_PATH = SYNTH_DATASET_DIR / "synthetic_confounds.csv"
SYNTH_MANIFEST_PATH = SYNTH_DATASET_DIR / "synthetic_manifest.json"

MODELS_DIR = ROOT / "models"
OUT_BASE = ROOT / "output"
CROSS_MODEL_DIR = OUT_BASE / "cross_model_analysis"

# Parametri sperimentali condivisi
MODALITIES = ("audio", "video")
PROMPT = "How many times does the action repeat? Respond with a single integer."
VIDEO_PARAMS = {"fps": 8.0, "max_frames": 256, "total_pixels": 8388608}
MAX_NEW_TOKENS = 16

N_SPLITS = 5
N_PERM = 2000
N_BOOT = 2000
SEED = 42

# Griglia logaritmica standard per Nested Cross-Validation Ridge (7 ordini di grandezza)
RIDGE_ALPHA_GRID = np.logspace(-2, 5, 15)

# Colonne metadati opzionali preservate lungo tutta la pipeline
METADATA_EXTRA_COLS = (
    "source_group",
    "stimulus_family",
    "family_split_fold",
    "split_type",
    "manipulation_subset",
    "sampling_preserves_count",
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    folder: str
    family: str  # "wemm" | "hf_native"
    architecture: str
    objective: str
    trust_remote_code: bool = True
    enable_thinking: bool | None = False
    total_params_b: float | None = None
    active_params_b: float | None = None
    is_moe: bool | None = False
    encoder_type: str | None = "dedicated_av"

    @property
    def path(self) -> Path:
        p = Path(self.folder)
        return p if p.is_absolute() else MODELS_DIR / p


MODELS: dict[str, ModelSpec] = {
    "wemm-2b": ModelSpec(
        key="wemm-2b",
        folder="WeMM-Video-2B",
        family="wemm",
        architecture="Dense, encoder dedicati",
        objective="Studio pilota",
        total_params_b=2.0,
        active_params_b=2.0,
        is_moe=False,
        encoder_type="dedicated_av",
    ),
    "wemm-4b": ModelSpec(
        key="wemm-4b",
        folder="WeMM-Video-4B",
        family="wemm",
        architecture="Dense, encoder dedicati",
        objective="Scaling",
        total_params_b=4.0,
        active_params_b=4.0,
        is_moe=False,
        encoder_type="dedicated_av",
    ),
    "wemm-9b": ModelSpec(
        key="wemm-9b",
        folder="WeMM-Video-9B",
        family="wemm",
        architecture="Dense, encoder dedicati",
        objective="Scaling",
        total_params_b=9.0,
        active_params_b=9.0,
        is_moe=False,
        encoder_type="dedicated_av",
    ),
    "wemm-35b-a3b": ModelSpec(
        key="wemm-35b-a3b",
        folder="WeMM-Video-35B-A3B",
        family="wemm",
        architecture="Mixture of Experts",
        objective="Routing e specializzazione funzionale",
        total_params_b=35.0,
        active_params_b=3.0,
        is_moe=True,
        encoder_type="dedicated_av",
    ),
    "gemma4-12b": ModelSpec(
        key="gemma4-12b",
        folder="Gemma-4-12B-Unified",
        family="hf_native",
        architecture="Dense, encoder-free",
        objective="Confronto architetturale",
        trust_remote_code=False,
        enable_thinking=None,
        total_params_b=12.0,
        active_params_b=12.0,
        is_moe=False,
        encoder_type="encoder_free_unified",
    ),
}


def resolve_model(model_arg: str) -> ModelSpec:
    if model_arg in MODELS:
        return MODELS[model_arg]
    path = Path(model_arg)
    if not path.is_absolute() and not path.exists():
        path = MODELS_DIR / model_arg
    name = path.name.lower()
    is_wemm = "wemm" in name
    return ModelSpec(
        key=name,
        folder=str(path),
        family="wemm" if is_wemm else "hf_native",
        architecture="unknown",
        objective="custom",
        trust_remote_code=is_wemm,
        enable_thinking=False if is_wemm else None,
        total_params_b=None,
        active_params_b=None,
        is_moe=None,
        encoder_type="dedicated_av" if is_wemm else None,
    )


def resolve_dataset_paths(dataset_name: str = "extremcount") -> tuple[Path, Path]:
    if dataset_name == "synthetic":
        return SYNTH_DATASET_PATH, SYNTH_CONFOUNDS_PATH
    if dataset_name == "extremcount":
        return DATASET_PATH, CONFOUNDS_PATH
    raise ValueError(f"Dataset non supportato: '{dataset_name}'. Usa 'extremcount' o 'synthetic'.")


def get_run_dirs(
    spec: ModelSpec,
    run_name: str | None = None,
    dataset_name: str = "extremcount",
    prefer_existing_pilot: bool = False,
) -> dict[str, Path]:
    """Risolve tutte le directory di input/output separando rigorosamente extremcount e synthetic."""
    if dataset_name not in ("extremcount", "synthetic"):
        raise ValueError(f"Dataset non valido: '{dataset_name}'")

    folder = run_name or spec.key
    if dataset_name == "extremcount":
        base = OUT_BASE / folder
        if prefer_existing_pilot and run_name is None and spec.key == "wemm-2b":
            if not base.exists() and (OUT_BASE / "pilota").exists():
                base = OUT_BASE / "pilota"
    else:
        base = OUT_BASE / "synthetic" / folder

    ds_path, conf_path = resolve_dataset_paths(dataset_name)
    return {
        "out": base,
        "hidden": base / "hidden_states",
        "probe": base / "linear_probe",
        "rsa": base / "rsa",
        "alignment": base / "probe_alignment",
        "steering": base / "causal_steering",
        "patching": base / "activation_patching",
        "dataset_path": ds_path,
        "confounds_path": conf_path,
        "dataset_name": Path(dataset_name),
    }


def parse_args(description: str) -> tuple[ModelSpec, dict[str, Path]]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--model",
        default="wemm-2b",
        help=f"Chiave modello ({', '.join(MODELS)}) o percorso in models/",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Nome sottocartella in output/ (es. 'pilota'; per synthetic va in output/synthetic/<run-name>)",
    )
    parser.add_argument("--max-pairs", type=int, default=None, help="Limite per smoke test (solo step 02)")
    parser.add_argument(
        "--dataset",
        default="extremcount",
        choices=["extremcount", "synthetic"],
        help="Dataset di riferimento: 'extremcount' (default) o 'synthetic'",
    )
    args = parser.parse_args()
    spec = resolve_model(args.model)
    dirs = get_run_dirs(spec, args.run_name, dataset_name=args.dataset)
    if args.max_pairs is not None:
        if args.max_pairs < 1 or not args.run_name:
            parser.error("--max-pairs richiede un valore positivo e --run-name separato")
    dirs["max_pairs"] = args.max_pairs
    return spec, dirs


def set_global_seed(seed: int = SEED) -> None:
    """Inizializza i seed di Python, NumPy e PyTorch (CPU/CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def require_files(
    paths: list[Path],
    prerequisite_step: str,
    remediation_cmd: str | None = None,
    check_synthetic_media: bool = False,
) -> None:
    """Verifica esistenza e non-vuotezza degli artefatti richiesti prima dell'esecuzione."""
    missing = [p for p in paths if not p.exists() or p.stat().st_size == 0]
    if missing:
        details = "\n".join(
            f"  - File richiesto: {p.name} | Percorso atteso: {p.resolve()}" for p in missing
        )
        cmd_hint = remediation_cmd or f"python src/{prerequisite_step}"
        raise FileNotFoundError(
            f"Artefatti prerequisiti mancanti o vuoti:\n{details}\n"
            f"Script responsabile: {prerequisite_step}\n"
            f"Operazione necessaria: {cmd_hint}"
        )

    if check_synthetic_media:
        if SYNTH_MANIFEST_PATH.exists():
            manifest = json.loads(SYNTH_MANIFEST_PATH.read_text(encoding="utf-8"))
            if manifest.get("dry_run_metadata", False):
                raise RuntimeError(
                    "Il dataset sintetico è stato generato con '--dry-run-metadata' "
                    "(solo metadati CSV, senza stimoli audio/video renderizzati).\n"
                    "Script responsabile: 09_build_synthetic_dataset.py\n"
                    "Operazione necessaria: esegui 'python src/09_build_synthetic_dataset.py' senza '--dry-run-metadata'."
                )
        for p in paths:
            if p.suffix == ".csv" and "synthetic" in p.name:
                df = pd.read_csv(p)
                for col in ("audio_path", "video_path"):
                    if col in df.columns:
                        sample_media = [ROOT / str(rel) for rel in df[col].dropna()]
                        missing_media = [m for m in sample_media if not m.exists()]
                        if missing_media:
                            raise FileNotFoundError(
                                f"File multimediali sintetici mancanti (es. {missing_media[0]}).\n"
                                "Script responsabile: 09_build_synthetic_dataset.py\n"
                                "Operazione necessaria: esegui 'python src/09_build_synthetic_dataset.py' "
                                "senza '--dry-run-metadata'."
                            )


def get_prefill_length_col(df: pd.DataFrame, modality: str) -> str:
    """Restituisce la colonna con la lunghezza effettiva della sequenza di prefill."""
    preferred = f"{modality}_prefill_tokens"
    legacy = f"{modality}_tokens"
    if preferred in df.columns:
        return preferred
    if legacy in df.columns:
        return legacy
    raise KeyError(
        f"Colonna lunghezza prefill non trovata per '{modality}' (attese: '{preferred}' o '{legacy}')."
    )


def extract_source_groups(meta: pd.DataFrame) -> pd.Series:
    """Estrae il gruppo sorgente evitando leakage tra clip provenienti dallo stesso evento."""
    if "source_group" in meta.columns and meta["source_group"].notna().all():
        return meta["source_group"].astype(str)
    if "event_id" not in meta.columns:
        raise KeyError("Colonne 'source_group' ed 'event_id' assenti nei metadati.")
    return meta["event_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)


def exact_group_permutations(groups: pd.Series, y: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """Permutazione esatta senza reinserimento stratificata per cardinalità del gruppo sorgente."""
    if len(groups) != len(y):
        raise ValueError(f"Lunghezza incompatibile tra groups ({len(groups)}) e y ({len(y)}).")

    rng = np.random.default_rng(seed)
    g_arr = groups.to_numpy()
    uniq, inv = np.unique(g_arr, return_inverse=True)
    group_indices = [np.where(inv == g)[0] for g in range(len(uniq))]

    size_buckets: dict[int, list[int]] = {}
    for g_idx, members in enumerate(group_indices):
        size_buckets.setdefault(len(members), []).append(g_idx)

    fixed_samples = sum(sz for sz, g_list in size_buckets.items() if len(g_list) == 1)
    if len(y) > 0 and (fixed_samples / len(y)) > 0.20:
        warnings.warn(
            f"exact_group_permutations: {fixed_samples}/{len(y)} campioni appartengono a bucket "
            "singleton e restano fissi sotto permutazione esatta. "
            "Valuta un sottoinsieme bilanciato (1 stimolo per gruppo sorgente).",
            RuntimeWarning,
            stacklevel=2,
        )

    bucket_arrays = {sz: np.array(g_list, dtype=int) for sz, g_list in size_buckets.items()}
    perms = np.empty((len(y), n_perm), dtype=y.dtype)

    for b in range(n_perm):
        yp = np.empty_like(y)
        for sz, g_arr_bucket in bucket_arrays.items():
            perm_bucket = rng.permutation(g_arr_bucket) if len(g_arr_bucket) > 1 else g_arr_bucket
            for dst_g, src_g in zip(g_arr_bucket, perm_bucket):
                yp[group_indices[dst_g]] = y[group_indices[src_g]]
        perms[:, b] = yp

    return perms


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def orthonormal_span(matrix: np.ndarray) -> np.ndarray:
    """Base SVD a rango effettivo; non introduce direzioni arbitrarie per colonne nulle."""
    mat = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(mat).all():
        raise ValueError("Base non finita")
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    tol = max(mat.shape) * np.finfo(float).eps * (s[0] if len(s) else 0.0)
    return u[:, s > tol]


def family_holdout_splits(meta: pd.DataFrame, groups: pd.Series):
    families = meta["family_split_fold"].to_numpy()
    g = groups.to_numpy()
    for fam in np.unique(families):
        test = np.flatnonzero(families == fam)
        train = np.flatnonzero((families != fam) & ~np.isin(g, g[test]))
        if len(np.unique(g[train])) < 2 or not len(test):
            raise ValueError(f"Family fold {fam}: gruppi indipendenti insufficienti")
        yield train, test
