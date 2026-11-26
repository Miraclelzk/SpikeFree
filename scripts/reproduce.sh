#!/usr/bin/env bash
# Commands behind the paper's tables. Run from the repository root after building the PCA caches:
#     bash scripts/reproduce.sh [main|official|ablation|labels|factorial|all]
# Every run writes outputs/<exp>/<tag>.json and is skipped when that JSON already exists with the same config, so
# the script can be interrupted and restarted. Runs are serial; summarize with
#     python scripts/summarize.py --exp main      (or official / ablation / labels / factorial)
# Trailing --set values override configs/main.yaml (method spikefree, shortcut iand, T 1). The ANN methods use the
# real-valued (membrane) shortcut, so they pass shortcut=membrane.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

run() { python -m spikefree.run --config configs/main.yaml --set "$@" < /dev/null || echo "FAILED: $*"; }

DATASETS="WHLK WHHC HU PU IP SA"
ABL_DATASETS="WHLK WHHC HU PU"
LABEL_DATASETS="WHLK HU IP"
ANNS="ann ann_selfkd ann_a1 ann_a1r ann_a2 ann_a4"

# Main table: 30 labels per class, seeds 0-9. SpikeFree (iand, T=1), the reference ANN family, plus the rows the
# paper reports next to them (no distillation, membrane shortcut at T=1, and T=2 for both shortcuts).
main_table() {
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    for ds in $DATASETS; do
      run exp=main dataset=$ds seed=$seed
      for m in $ANNS; do run exp=main dataset=$ds seed=$seed method=$m shortcut=membrane; done
      run exp=main dataset=$ds seed=$seed method=spikefree_nokd
      run exp=main dataset=$ds seed=$seed shortcut=membrane
      run exp=main dataset=$ds seed=$seed T=2
      run exp=main dataset=$ds seed=$seed T=2 shortcut=membrane
    done
  done
}

# Houston 2013 official split (spatially disjoint, strictly inductive), seeds 0-4. Needs the HU:inductive cache.
official() {
  for seed in 0 1 2 3 4; do
    run exp=official dataset=HU split=official seed=$seed
    for m in $ANNS; do run exp=official dataset=HU split=official seed=$seed method=$m shortcut=membrane; done
    run exp=official dataset=HU split=official seed=$seed method=spikefree_nokd
    run exp=official dataset=HU split=official seed=$seed shortcut=membrane
    run exp=official dataset=HU split=official seed=$seed T=2
    run exp=official dataset=HU split=official seed=$seed T=2 shortcut=membrane
  done
}

# Ablations on WHLK / WHHC / HU / PU, seeds 0-4 (paired with the main runs of the same seeds). The reference row,
# the no-distillation row (spikefree_nokd), the membrane shortcut at T=1 and T=2 come from main_table. Depth
# ablations also run on the HU official split.
ablation() {
  for seed in 0 1 2 3 4; do
    for ds in $ABL_DATASETS; do
      for a in no_box kd_labeled_only kd_unlabeled_matched depth0 depth1 depth2; do
        run exp=ablation dataset=$ds seed=$seed ablation=$a
      done
      run exp=ablation dataset=$ds seed=$seed ablation=spike_shortcut shortcut=membrane
      for T in 4 8; do run exp=ablation dataset=$ds seed=$seed T=$T; done
      run exp=ablation dataset=$ds seed=$seed method=spikefree_patch
      run exp=ablation dataset=$ds seed=$seed method=ann_patch shortcut=membrane
    done
    for a in depth0 depth1 depth2; do
      run exp=ablation dataset=HU split=official seed=$seed ablation=$a
    done
  done
}

# Label-count curves: WHLK / HU / IP x 5, 10, 30, 50, 100 labels per class, seeds 0-4.
labels() {
  for seed in 0 1 2 3 4; do
    for ds in $LABEL_DATASETS; do
      for n in 5 10 30 50 100; do
        run exp=labels dataset=$ds seed=$seed n_per_class=$n
        for m in ann ann_selfkd; do run exp=labels dataset=$ds seed=$seed n_per_class=$n method=$m shortcut=membrane; done
      done
    done
  done
}

# Factorial: merge (iand / or) x binary unit (LIF / PACT 1-bit), T=1, seeds 0-9 on the six scenes and 0-4 on the
# HU official split. The (iand, LIF) cell is the main method (exp main / official).
factorial() {
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    for ds in $DATASETS; do
      for cell in "shortcut=or neuron=lif" "shortcut=iand neuron=pact1" "shortcut=or neuron=pact1"; do
        run exp=factorial dataset=$ds seed=$seed $cell
      done
    done
  done
  for seed in 0 1 2 3 4; do
    for cell in "shortcut=or neuron=lif" "shortcut=iand neuron=pact1" "shortcut=or neuron=pact1"; do
      run exp=factorial dataset=HU split=official seed=$seed $cell
    done
  done
}

case "${1:-all}" in
  main) main_table ;;
  official) official ;;
  ablation) ablation ;;
  labels) labels ;;
  factorial) factorial ;;
  all) main_table; official; ablation; labels; factorial ;;
  *) echo "usage: bash scripts/reproduce.sh [main|official|ablation|labels|factorial|all]" >&2; exit 2 ;;
esac
