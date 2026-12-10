#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
else
    PYTHON="python3"
fi

if [[ -d "$ROOT_DIR/src" ]]; then
    SRC_DIR="$ROOT_DIR/src"
else
    SRC_DIR="$ROOT_DIR"
fi

usage() {
    cat <<EOF
Uso:
  ./run.sh -<modello> [--from <step>] [--dataset <extremcount|synthetic>]

Modelli supportati (case-insensitive, con o senza '-' iniziale):
  -pilota          -> WeMM-Video-2B (output/pilota)
  -WeMM-2B         -> WeMM-Video-2B (output/wemm-2b)
  -WeMM-4B         -> WeMM-Video-4B (output/wemm-4b)
  -WeMM-9B         -> WeMM-Video-9B (output/wemm-9b)
  -WeMM-35B-A3B    -> WeMM-Video-35B-A3B (output/wemm-35b-a3b)
  -gemma4-12B      -> Gemma-4-12B-Unified (output/gemma4-12b)

Opzioni:
  --from <02..08>               Parte da uno step specifico (default: 02)
  --dataset <extremcount|synthetic>  Seleziona il dataset (default: extremcount)
  -h, --help                    Mostra questo messaggio
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

RAW_ARG="$1"
shift

if [[ "$RAW_ARG" == "-h" || "$RAW_ARG" == "--help" ]]; then
    usage
    exit 0
fi

MODEL_NORM="$(echo "${RAW_ARG#-}" | tr '[:upper:]' '[:lower:]')"
START_STEP="02"
DATASET_NAME="extremcount"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from)
            START_STEP="$2"
            shift 2
            ;;
        --dataset)
            DATASET_NAME="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Errore: opzione non riconosciuta '$1'"
            usage
            exit 1
            ;;
    esac
done

RUN_NAME=""
case "$MODEL_NORM" in
    pilota)
        MODEL_KEY="wemm-2b"
        RUN_NAME="pilota"
        ;;
    wemm-2b|wemm-video-2b)
        MODEL_KEY="wemm-2b"
        ;;
    wemm-4b|wemm-video-4b)
        MODEL_KEY="wemm-4b"
        ;;
    wemm-9b|wemm-video-9b)
        MODEL_KEY="wemm-9b"
        ;;
    wemm-35b-a3b|wemm-video-35b-a3b)
        MODEL_KEY="wemm-35b-a3b"
        ;;
    gemma4-12b|gemma-4-12b|gemma-4-12b-unified)
        MODEL_KEY="gemma4-12b"
        ;;
    *)
        MODEL_KEY="${RAW_ARG#-}"
        ;;
esac

if [[ -n "$RUN_NAME" ]]; then
    OUT_FOLDER="$RUN_NAME"
elif [[ "$DATASET_NAME" == "synthetic" ]]; then
    OUT_FOLDER="${MODEL_KEY}_synthetic"
else
    OUT_FOLDER="$MODEL_KEY"
fi

OUT_DIR="$ROOT_DIR/output/$OUT_FOLDER"
mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"

if [[ "$DATASET_NAME" == "synthetic" ]]; then
    if [[ ! -f "$ROOT_DIR/data/synthetic/synthetic_count_pairs.csv" ]]; then
        echo "=== [09] Costruzione dataset sintetico controllato ==="
        "$PYTHON" "$SRC_DIR/09_build_synthetic_dataset.py" | tee -a "$LOG_FILE"
    fi
else
    if [[ ! -f "$ROOT_DIR/data/dataset/count_pairs.csv" && -f "$SRC_DIR/01_build_dataset.py" ]]; then
        echo "=== [01] Costruzione dataset appaiato ==="
        "$PYTHON" "$SRC_DIR/01_build_dataset.py" | tee -a "$LOG_FILE"
    fi
fi

STEPS=(
    "02_run_behavioral.py"
    "03_extract_hidden_states.py"
    "04_linear_probe.py"
    "05_rsa.py"
    "06_probe_alignment.py"
    "07_causal_steering.py"
    "08_activation_patching.py"
)

EXTRA_ARGS=(--model "$MODEL_KEY" --dataset "$DATASET_NAME")
if [[ -n "$RUN_NAME" ]]; then
    EXTRA_ARGS+=(--run-name "$RUN_NAME")
fi

echo "============================================================" | tee -a "$LOG_FILE"
echo "Avvio esperimento | model=$MODEL_KEY | dataset=$DATASET_NAME | output=output/$OUT_FOLDER" | tee -a "$LOG_FILE"
echo "Data: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

STARTED=0
for step in "${STEPS[@]}"; do
    STEP_NUM="${step%%_*}"
    if [[ "$STEP_NUM" == "$START_STEP" || "$STARTED" -eq 1 ]]; then
        STARTED=1
        echo "" | tee -a "$LOG_FILE"
        echo ">>> Esecuzione $step (${EXTRA_ARGS[*]}) <<<" | tee -a "$LOG_FILE"
        "$PYTHON" "$SRC_DIR/$step" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
    fi
done

if [[ "$STARTED" -eq 0 ]]; then
    echo "Errore: step '--from $START_STEP' non valido (usa 02, 03, 04, 05, 06, 07 o 08)."
    exit 1
fi

echo "" | tee -a "$LOG_FILE"
echo "Completato con successo: output/$OUT_FOLDER" | tee -a "$LOG_FILE"