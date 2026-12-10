#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
else
    PYTHON="python3"
fi

usage() {
    cat <<EOF
Uso:
  ./run.sh -<modello> [--from <step>]

Modelli supportati:
  -pilota          -> WeMM-Video-2B (output/pilota)
  -WeMM-4B         -> WeMM-Video-4B (output/wemm-4b)
  -WeMM-9B         -> WeMM-Video-9B (output/wemm-9b)
  -WeMM-35B-A3B    -> WeMM-Video-35B-A3B (output/wemm-35b-a3b)
  -gemma4-12B      -> Gemma-4-12B-Unified (output/gemma4-12b)

Opzioni:
  --from <02..07>  Parte da uno step specifico (default: 02)
  -h, --help       Mostra questo messaggio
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
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from)
            START_STEP="$2"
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

OUT_FOLDER="${RUN_NAME:-$MODEL_KEY}"
OUT_DIR="$ROOT_DIR/output/$OUT_FOLDER"
mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"

if [[ ! -f "$ROOT_DIR/data/dataset/count_pairs.csv" ]]; then
    echo "=== [01] Costruzione dataset appaiato ==="
    "$PYTHON" "$ROOT_DIR/src/01_build_dataset.py" | tee -a "$LOG_FILE"
fi

STEPS=(
    "02_run_behavioral.py"
    "03_extract_hidden_states.py"
    "04_linear_probe.py"
    "05_rsa.py"
    "06_probe_alignment.py"
    "07_causal_steering.py"
)

EXTRA_ARGS=(--model "$MODEL_KEY")
if [[ -n "$RUN_NAME" ]]; then
    EXTRA_ARGS+=(--run-name "$RUN_NAME")
fi

echo "============================================================" | tee -a "$LOG_FILE"
echo "Avvio esperimento | model=$MODEL_KEY | output=output/$OUT_FOLDER" | tee -a "$LOG_FILE"
echo "Data: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

STARTED=0
for step in "${STEPS[@]}"; do
    STEP_NUM="${step%%_*}"
    if [[ "$STEP_NUM" == "$START_STEP" || "$STARTED" -eq 1 ]]; then
        STARTED=1
        echo "" | tee -a "$LOG_FILE"
        echo ">>> Esecuzione $step (${EXTRA_ARGS[*]}) <<<" | tee -a "$LOG_FILE"
        "$PYTHON" "$ROOT_DIR/src/$step" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
    fi
done

if [[ "$STARTED" -eq 0 ]]; then
    echo "Errore: step '--from $START_STEP' non valido (usa 02, 03, 04, 05, 06 o 07)."
    exit 1
fi

echo "" | tee -a "$LOG_FILE"
echo "Completato con successo: output/$OUT_FOLDER" | tee -a "$LOG_FILE"