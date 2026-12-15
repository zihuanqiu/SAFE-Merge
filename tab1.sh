#!/usr/bin/env bash
# SAFE-Merge • CLIP vision experiments (Tables 1 and S.5)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export SAFE_DATA_ROOT="${SAFE_DATA_ROOT:-$PWD/data}"
backbones=(b32)
case "${1:-}" in
  b32|b16|l14) backbones=("$1"); shift ;;
  all) backbones=(b32 b16 l14); shift ;;
esac
mode="${1:-run}"
if (( $# > 1 )) || [[ "$mode" != run && "$mode" != --summary && "$mode" != --check ]]; then
  echo 'Usage: bash tab1.sh [b32|b16|l14|all] [--check|--summary]' >&2
  exit 2
fi
if [[ "$mode" == run ]]; then
  for dir in ImageNet/val imagenet-r objectnet-1.0/{images,mappings}; do
    [[ -d "$SAFE_DATA_ROOT/$dir" ]] || { echo "Missing $SAFE_DATA_ROOT/$dir. Set SAFE_DATA_ROOT." >&2; exit 1; }
  done
fi
for backbone in "${backbones[@]}"; do
  case "$backbone" in
    b32) model=clip-vit-base-patch32; root=outputs/table1; short=0.5; long=0.3 ;;
    b16) model=clip-vit-base-patch16; root=outputs/b16; short=0.7; long=0.5 ;;
    l14) model=clip-vit-large-patch14; root=outputs/l14; short=0.7; long=0.5 ;;
  esac
  echo "SAFE-Merge | $model"
  if [[ "$mode" == --summary ]]; then
    python table1.py "$root"
    continue
  fi
  for suite in TA8 TALL14 TALL20; do
    keep=$long
    if [[ "$suite" == TA8 ]]; then keep=$short; fi
    for seed in {42..51}; do
      args=(
        "fabric.loggers.root_dir=$root"
        "fabric.loggers.name=$suite"
        "fabric.loggers.version=$seed"
        method=safe_merge/safe_merge
        "method.seed=$seed"
        "method.patch_keep_ratio=$keep"
        "modelpool=CLIPVisionModelPool/${model}_${suite}_model_only"
        "taskpool=CLIPVisionModelTaskPool/clip-vit-classification_$suite"
        "modelpool.processor.pretrained_model_name_or_path=openai/$model"
        "taskpool.base_model=openai/$model"
        post_eval_taskpool=clip-vit-classification_post_eval
        "post_eval_taskpool.base_model=openai/$model"
      )
      if [[ "$mode" == --check ]]; then
        python -m fusion_bench.scripts.cli "${args[@]}" --cfg job --resolve
        break
      fi
      run_dir="$root/$suite/version_$seed"
      if [[ -e "$run_dir" ]]; then
        if python table1.py --complete "$run_dir" "$suite"; then continue; fi
        echo "Incomplete run: move $run_dir aside before retrying." >&2
        exit 1
      fi
      python -m fusion_bench.scripts.cli "${args[@]}"
      python table1.py --complete "$run_dir" "$suite"
    done
  done
  if [[ "$mode" == run ]]; then python table1.py "$root"; fi
done
