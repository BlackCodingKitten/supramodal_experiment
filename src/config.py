import argparse
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Percorsi dati e modelli
RAW_DIR = ROOT / "data" / "raw"
ANNOTATIONS_DIR = RAW_DIR / "annotations"
MEDIA_DIR = RAW_DIR / "media"
DATASET_DIR = ROOT / "data" / "dataset"
DATASET_PATH = DATASET_DIR / "count_pairs.csv"
MODELS_DIR = ROOT / "models"
OUT_BASE = ROOT / "output"
CONFOUNDS_PATH = DATASET_DIR / "stimulus_confounds.csv"
CONFOUNDS_DIAG_PATH = DATASET_DIR / "confounds_diagnostics.csv"

# Parametri sperimentali condivisi
MODALITIES = ("audio", "video")
PROMPT = "How many times does the action repeat? Respond with a single integer."
VIDEO_PARAMS = {"fps": 8.0, "max_frames": 256, "total_pixels": 8388608}
MAX_NEW_TOKENS = 16

N_SPLITS = 5
N_PERM = 2000
N_BOOT = 2000
SEED = 42


@dataclass(frozen=True)
class ModelSpec:
    key: str
    folder: str
    family: str  # "wemm" | "hf_native"
    architecture: str
    objective: str
    trust_remote_code: bool = True
    enable_thinking: bool | None = False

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
    ),
    "wemm-4b": ModelSpec(
        key="wemm-4b",
        folder="WeMM-Video-4B",
        family="wemm",
        architecture="Dense, encoder dedicati",
        objective="Scaling",
    ),
    "wemm-9b": ModelSpec(
        key="wemm-9b",
        folder="WeMM-Video-9B",
        family="wemm",
        architecture="Dense, encoder dedicati",
        objective="Scaling",
    ),
    "wemm-35b-a3b": ModelSpec(
        key="wemm-35b-a3b",
        folder="WeMM-Video-35B-A3B",
        family="wemm",
        architecture="Mixture of Experts",
        objective="Routing e specializzazione funzionale",
    ),
    "gemma4-12b": ModelSpec(
        key="gemma4-12b",
        folder="Gemma-4-12B-Unified",
        family="hf_native",
        architecture="Dense, encoder-free",
        objective="Confronto architetturale",
        trust_remote_code=False,
        enable_thinking=None,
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
        architecture="custom",
        objective="custom",
        trust_remote_code=is_wemm,
        enable_thinking=False if is_wemm else None,
    )


def get_run_dirs(spec: ModelSpec, run_name: str | None = None) -> dict[str, Path]:
    base = OUT_BASE / (run_name or spec.key)
    return {
        "out": base,
        "hidden": base / "hidden_states",
        "probe": base / "linear_probe",
        "rsa": base / "rsa",
        "alignment": base / "probe_alignment",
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
        help="Nome sottocartella in output/ (default: chiave modello, es. 'pilota')",
    )
    args = parser.parse_args()
    spec = resolve_model(args.model)
    return spec, get_run_dirs(spec, args.run_name)