#!/usr/bin/env bash
# Run one selected subtask or historical ablation with portable local caches.
set -euo pipefail

polar_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
polar_workspace="${POLAR_WORKSPACE:-$(dirname -- "$polar_repo")}"

polar_usage() {
    cat <<'USAGE'
Run one experiment at a time:
  bash scripts/run_confirmation.sh subtask1 run
  bash scripts/run_confirmation.sh subtask2 run
  bash scripts/run_confirmation.sh subtask3 run

Run one historical ablation:
  bash scripts/run_confirmation.sh ablation subtask2 no_fgm run

Stages (default: plan):
  plan       Validate data/config only. No model loading or training.
  run        Train and evaluate this experiment only.
             Final: official test + separate dev oracle. Ablation: dev oracle.
  train      Train this experiment only.
  evaluate   Final configs only: official-test predictions and metrics.
  oracle     Existing checkpoints only: dev oracle evaluation.

Ablation variants:
  subtask1: baseline, no_fgm, no_fgm_no_llrd
  subtask2: baseline, no_asl, no_transfer, no_fgm, no_fgm_no_llrd
  subtask3: baseline, no_asl, no_transfer, no_fgm, no_fgm_no_llrd

Run final S1 first for S2/S3 encoder transfer and the prediction gate.
Additional options, such as --run-dir or --num-workers, are passed to the runner.
For an explicitly combined job, the legacy plan/train/evaluate/oracle/all commands
remain available. Selecting subtaskN or an ablation always restricts the config.
USAGE
}

polar_target="${1:-help}"
if (( $# > 0 )); then
    shift
fi
polar_selection=()
polar_kind="combined"
case "$polar_target" in
    help|-h|--help)
        polar_usage
        exit 0
        ;;
    subtask1|subtask2|subtask3)
        polar_kind="final"
        polar_selection=(--configs "$polar_repo/configs/$polar_target.yaml")
        polar_stage="${1:-plan}"
        if (( $# > 0 )); then shift; fi
        ;;
    ablation)
        if (( $# < 2 )); then
            polar_usage >&2
            exit 2
        fi
        polar_task="$1"
        polar_variant="$2"
        shift 2
        case "$polar_task" in
            subtask1|subtask2|subtask3) ;;
            *) printf 'Unknown subtask: %s\n' "$polar_task" >&2; exit 2 ;;
        esac
        case "$polar_variant" in
            baseline|no_asl|no_transfer|no_fgm|no_fgm_no_llrd) ;;
            *) printf 'Unknown ablation variant: %s\n' "$polar_variant" >&2; exit 2 ;;
        esac
        polar_config="$polar_repo/configs/ablations/$polar_task/$polar_variant.yaml"
        if [[ ! -f "$polar_config" ]]; then
            printf 'No historical config for %s/%s\n' "$polar_task" "$polar_variant" >&2
            exit 2
        fi
        polar_kind="ablation"
        polar_selection=(--configs "$polar_config")
        polar_stage="${1:-plan}"
        if (( $# > 0 )); then shift; fi
        ;;
    plan|train|evaluate|oracle|all)
        polar_stage="$polar_target"
        ;;
    *)
        printf 'Unknown experiment: %s\n' "$polar_target" >&2
        polar_usage >&2
        exit 2
        ;;
esac

case "$polar_stage" in
    plan|run|train|evaluate|oracle|all) ;;
    *) printf 'Unknown stage: %s\n' "$polar_stage" >&2; exit 2 ;;
esac
if [[ "$polar_kind" == ablation && ( "$polar_stage" == evaluate || "$polar_stage" == all ) ]]; then
    printf 'Use run, train, or oracle for an ablation; its protocol is dev oracle.\n' >&2
    exit 2
fi
if [[ "$polar_kind" != combined ]]; then
    for polar_argument in "$@"; do
        case "$polar_argument" in
            --configs|--configs=*)
                printf 'Named commands select exactly one config; use the combined entry point for --configs.\n' >&2
                exit 2
                ;;
        esac
    done
fi

cd "$polar_repo"
export USE_TF=0 USE_FLAX=0
export CUDA_VISIBLE_DEVICES="${POLAR_CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
polar_hf_home="${HF_HOME:-$polar_workspace/.cache/huggingface}"
polar_hub_cache="${HF_HUB_CACHE:-${POLAR_CACHE_DIR:-$polar_hf_home/hub}}"
export HF_HOME="$polar_hf_home"
export HF_HUB_CACHE="$polar_hub_cache"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export POLAR_CACHE_DIR="$polar_hub_cache"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export PYTHONPATH="$polar_repo/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${POLAR_PYTHON:-}" ]]; then
    polar_python="$POLAR_PYTHON"
elif [[ -x "$polar_repo/.venv/bin/python" ]]; then
    polar_python="$polar_repo/.venv/bin/python"
else
    polar_python="${PYTHON:-python3}"
fi
polar_data_dir="${POLAR_DATA_DIR:-$polar_workspace/data-public}"
polar_run_dir="${POLAR_CONFIRM_RUN:-${POLAR_RUN_DIR:-$polar_workspace/outputs/confirmation-01}}"
polar_model_name="${POLAR_MODEL_NAME:-nghuyong/ernie-3.0-xbase-zh}"
polar_device="${POLAR_DEVICE:-cuda}"
polar_options=(
    --data-dir "$polar_data_dir"
    --cache-dir "$polar_hub_cache"
    --run-dir "$polar_run_dir"
    --model-name "$polar_model_name"
    --device "$polar_device"
)
polar_invoke() {
    "$polar_python" -u "$polar_repo/scripts/confirm_results.py" "$1" \
        "${polar_options[@]}" "${polar_selection[@]}" "${@:2}"
}

if [[ "$polar_stage" == run && "$polar_kind" == ablation ]]; then
    # Stop after a failed training command. The next invocation never trains
    # another variant or upstream model.
    polar_invoke train "$@"
    polar_invoke oracle "$@"
else
    if [[ "$polar_stage" == run ]]; then polar_stage=all; fi
    polar_invoke "$polar_stage" "$@"
fi
