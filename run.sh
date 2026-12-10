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
  ./run.sh -<modello> [--dataset <extremcount|synthetic>] [--from <02..08>] [--to <02..08>] [--run-name NAME] [--max-pairs N] [--skip-steering] [--with-patching]
  ./run.sh --prepare-only --dataset <extremcount|synthetic>
  ./run.sh --cross-model [--dataset <extremcount|synthetic>]

Modelli supportati:
  -pilota          -> WeMM-Video-2B (output/pilota su extremcount; output/synthetic/pilota su synthetic)
  -WeMM-2B         -> WeMM-Video-2B
  -WeMM-4B         -> WeMM-Video-4B
  -WeMM-9B         -> WeMM-Video-9B
  -WeMM-35B-A3B    -> WeMM-Video-35B-A3B
  -gemma4-12B      -> Gemma-4-12B-Unified

Opzioni:
  --dataset <name>   Dataset: extremcount (default) | synthetic
  --from <02..08>    Riprende dal passo indicato (default: 02)
  --to <02..08>      Termina dopo lo step indicato
  --run-name NAME    Directory separata per il run
  --max-pairs N      Limite per smoke test (richiede --run-name)
  --skip-steering    Salta lo step 07_causal_steering.py
  --with-patching    Include lo step 08_activation_patching.py (disattivo di default per costo GPU)
  --prepare-only     Prepara solo dataset e confondenti (01 + 01b oppure 09)
  --cross-model      Esegue 10_cross_model_analysis.py sui modelli disponibili
  -h, --help         Mostra questo messaggio
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

RAW_ARG=""
DATASET="extremcount"
START_STEP="02"
END_STEP="08"
CUSTOM_RUN=""
MAX_PAIRS=""
SKIP_STEERING=0
WITH_PATCHING=0
PREPARE_ONLY=0
RUN_CROSS_MODEL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --from)
            START_STEP="$2"
            shift 2
            ;;
        --to)
            END_STEP="$2"; shift 2 ;;
        --run-name)
            CUSTOM_RUN="$2"; shift 2 ;;
        --max-pairs)
            MAX_PAIRS="$2"; shift 2 ;;
        --skip-steering)
            SKIP_STEERING=1
            shift
            ;;
        --with-patching)
            WITH_PATCHING=1
            shift
            ;;
        --prepare-only)
            PREPARE_ONLY=1
            shift
            ;;
        --cross-model)
            RUN_CROSS_MODEL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            if [[ -z "$RAW_ARG" ]]; then
                RAW_ARG="$1"
                shift
            else
                echo "Errore: opzione non riconosciuta '$1'"
                usage
                exit 1
            fi
            ;;
        *)
            if [[ -z "$RAW_ARG" ]]; then
                RAW_ARG="$1"
                shift
            else
                echo "Errore: argomento inatteso '$1'"
                usage
                exit 1
            fi
            ;;
    esac
done

if [[ ! "$START_STEP" =~ ^0[2-8]$ || ! "$END_STEP" =~ ^0[2-8]$ || "$START_STEP" > "$END_STEP" ]]; then
    echo "Intervallo step non valido" >&2; exit 1
fi
if [[ "$START_STEP" == "08" ]]; then WITH_PATCHING=1; fi
if [[ "$START_STEP" == "07" && "$SKIP_STEERING" == 1 ]]; then echo "Step 07 richiesto ma escluso" >&2; exit 1; fi
if [[ -n "$MAX_PAIRS" && ( -z "$CUSTOM_RUN" || ! "$MAX_PAIRS" =~ ^[1-9][0-9]*$ ) ]]; then
    echo "--max-pairs richiede --run-name separato e un intero positivo" >&2; exit 1
fi

prepare_dataset() {
    if [[ "$DATASET" == "extremcount" ]]; then
        if [[ ! -f "$ROOT_DIR/data/dataset/count_pairs.csv" ]]; then
            echo "=== [01] Costruzione dataset ExtremCountAV ==="
            "$PYTHON" "$ROOT_DIR/src/01_build_dataset.py"
        fi
        if [[ ! -f "$ROOT_DIR/data/dataset/stimulus_confounds.csv" ]]; then
            echo "=== [01b] Estrazione confondenti ExtremCountAV ==="
            "$PYTHON" "$ROOT_DIR/src/01b_extract_confounds.py"
        fi
    elif [[ "$DATASET" == "synthetic" ]]; then
        if [[ ! -s "$ROOT_DIR/data/synthetic/synthetic_count_pairs.csv" || ! -s "$ROOT_DIR/data/synthetic/synthetic_confounds.csv" || ! -s "$ROOT_DIR/data/synthetic/synthetic_manifest.json" ]] || ! "$PYTHON" -c 'import json,sys; sys.exit(1 if json.load(open(sys.argv[1])).get("dry_run_metadata") else 0)' "$ROOT_DIR/data/synthetic/synthetic_manifest.json"; then
            echo "=== [09] Costruzione dataset sintetico controllato ==="
            "$PYTHON" "$ROOT_DIR/src/09_build_synthetic_dataset.py"
        fi
    else
        echo "Errore: dataset '$DATASET' non valido (usa extremcount o synthetic)."
        exit 1
    fi
}

if [[ "$PREPARE_ONLY" -eq 1 ]]; then
    prepare_dataset
    exit 0
fi

if [[ "$RUN_CROSS_MODEL" -eq 1 ]]; then
    echo "=== [10] Analisi Cross-Model (dataset=$DATASET) ==="
    "$PYTHON" "$ROOT_DIR/src/10_cross_model_analysis.py" --dataset "$DATASET"
    exit 0
fi

if [[ -z "$RAW_ARG" ]]; then
    echo "Errore: specifica un modello (es. -pilota, -WeMM-4B) oppure --prepare-only / --cross-model."
    usage
    exit 1
fi

MODEL_NORM="$(echo "${RAW_ARG#-}" | tr '[:upper:]' '[:lower:]')"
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

if [[ -n "$CUSTOM_RUN" ]]; then RUN_NAME="$CUSTOM_RUN"; fi
OUT_FOLDER="${RUN_NAME:-$(basename "$MODEL_KEY" | tr '[:upper:]' '[:lower:]')}"
if [[ "$DATASET" == "synthetic" ]]; then
    OUT_DIR="$ROOT_DIR/output/synthetic/$OUT_FOLDER"
else
    OUT_DIR="$ROOT_DIR/output/$OUT_FOLDER"
fi
mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"

prepare_dataset 2>&1 | tee -a "$LOG_FILE"

STEPS=(
    "02_run_behavioral.py"
    "03_extract_hidden_states.py"
    "04_linear_probe.py"
    "05_rsa.py"
    "06_probe_alignment.py"
    "07_causal_steering.py"
    "08_activation_patching.py"
)

EXTRA_ARGS=(--model "$MODEL_KEY" --dataset "$DATASET")
if [[ -n "$RUN_NAME" ]]; then
    EXTRA_ARGS+=(--run-name "$RUN_NAME")
fi

if [[ -n "$MAX_PAIRS" ]]; then EXTRA_ARGS+=(--max-pairs "$MAX_PAIRS"); fi

echo "============================================================" | tee -a "$LOG_FILE"
echo "Avvio esperimento | model=$MODEL_KEY | dataset=$DATASET | output=$OUT_DIR" | tee -a "$LOG_FILE"
echo "Data: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

STARTED=0
for step in "${STEPS[@]}"; do
    STEP_NUM="${step%%_*}"
    if [[ "$STEP_NUM" > "$END_STEP" ]]; then break; fi
    if [[ "$STEP_NUM" == "$START_STEP" || "$STARTED" -eq 1 ]]; then
        STARTED=1
        if [[ "$STEP_NUM" == "07" && "$SKIP_STEERING" -eq 1 ]]; then
            echo ">>> Skip $step (--skip-steering) <<<" | tee -a "$LOG_FILE"
            continue
        fi
        if [[ "$STEP_NUM" == "08" && "$WITH_PATCHING" -eq 0 ]]; then
            echo ">>> Skip $step (usa --with-patching per includerlo) <<<" | tee -a "$LOG_FILE"
            continue
        fi
        echo "" | tee -a "$LOG_FILE"
        echo ">>> Esecuzione $step (${EXTRA_ARGS[*]}) <<<" | tee -a "$LOG_FILE"
        "$PYTHON" "$ROOT_DIR/src/$step" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
    fi
done

if [[ "$STARTED" -eq 0 ]]; then
    echo "Errore: step '--from $START_STEP' non valido (usa 02..08)."
    exit 1
fi

echo "" | tee -a "$LOG_FILE"
echo "Completato con successo: $OUT_DIR" | tee -a "$LOG_FILE"