#!/usr/bin/env bash
# Every experiment in the README, in order. Safe to stop and rerun: finished stages are skipped
# and an interrupted training run resumes from its last saved state (every 1000 steps).
#
#   bash scripts/run_all.sh            # PY=python WORKERS=4 by default
#
# Needs one CUDA GPU (about 4 GB). On an RTX 4060 Laptop GPU: demonstrations about 20 min and
# grounding scenes about 2 min (CPU), each training run 55-70 min, each evaluation about 10 min.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
WORKERS=${WORKERS:-4}
mkdir -p logs results

# 1. data: 6000 training and 200 validation demonstrations, 100k single-frame grounding scenes
$PY scripts/generate.py --episodes 6000 --out data/train --seed 0 --workers 6
$PY scripts/generate.py --episodes 200 --shard-size 50 --split test_id --out data/val --seed 1 --workers 6
[ -f data/ground/labels.npz ] || $PY scripts/generate_grounding.py --samples 100000 --workers 8

# 2. the scripted expert on the evaluation tasks (the ceiling)
[ -f results/eval_expert.json ] || $PY scripts/evaluate.py --policy expert > logs/eval_expert.log

trained() {   # training finished (its log records the total time)
  $PY -c "import json, sys; sys.exit(0 if 'seconds' in json.load(open('results/train_$1.json')) else 1)" 2>/dev/null
}

ev() {        # ev TAG [evaluate.py options]: evaluate once, 200 episodes per test split
  local tag=$1; shift
  [ -f "results/eval_$tag.json" ] || $PY scripts/evaluate.py --tag "$tag" "$@" > "logs/eval_$tag.log" 2>&1
}

train() {     # train TAG [train.py options], resuming if interrupted
  local tag=$1; shift
  trained "$tag" || $PY scripts/train.py --tag "$tag" --workers "$WORKERS" --resume "$@" >> "logs/train_$tag.log" 2>&1
}

# 3. the action head. The same network decoded three ways, and the continuous head with two losses.
train base                                 # continuous head, L1 loss
ev base --checkpoint checkpoints/base.pt
train noground --no-ground                 # the same without grounding: plain behaviour cloning
ev noground --checkpoint checkpoints/noground.pt
train discrete --head discrete             # action tokens, cross-entropy: the main model
ev discrete --checkpoint checkpoints/discrete.pt                              # most likely bin
ev discrete_mean --checkpoint checkpoints/discrete.pt --decode mean           # expected value
ev discrete_sample --checkpoint checkpoints/discrete.pt --decode sample       # sampled: the main result
train mse --loss mse                       # continuous head, squared error
ev mse --checkpoint checkpoints/mse.pt

# 4. one change at a time from the main model, all decoded by sampling
for spec in "noground --no-ground" "nocotrain --ground-batch 0" "data3000 --episodes 3000" \
            "data1500 --episodes 1500" "nowrist --no-wrist" "chunk1 --chunk 1"; do
  set -- $spec
  tag=disc_$1; shift
  train "$tag" --head discrete "$@"
  ev "$tag" --checkpoint "checkpoints/$tag.pt" --decode sample
done

# 5. the main model with the instruction removed, and executing 4 actions per prediction
ev discrete_blank --checkpoint checkpoints/discrete.pt --decode sample --language blank
ev discrete_exec4 --checkpoint checkpoints/discrete.pt --decode sample --exec 4

# 6. why the L1 head does not turn the wrist and the most likely token does not let go
for tag in base mse discrete; do
  [ -f "results/wrist_$tag.json" ] || $PY scripts/wrist_diagnosis.py --checkpoint "checkpoints/$tag.pt"
done

# 7. figures and the rollout animation
$PY scripts/make_figures.py
$PY scripts/pointing_figure.py
$PY scripts/rollouts.py
