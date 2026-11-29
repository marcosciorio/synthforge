#!/bin/zsh
# Runs the whole evaluation from start to end: a quick run on two presets, then the full run.
# The stages are described in README.md, in the same order:
#   1. preparation              p01-p03
#   2. choice of the model      p04-p07   (on the development set; the 122 test sounds are not used)
#   3. test on the 122 sounds   p08-p13
#   4. analysis                 p14-p19   (on results_final/)
# p20 (generation with the contrastive adapter on the development set) is a side experiment and runs separately.
#
#   ./run_all.sh           quick run, then full run
#   ./run_all.sh --quick   quick run only, in results_quick/
#   ./run_all.sh --force   run on battery power as well
#
# Each step resumes from the missing results if the run is interrupted.
set -e
cd "$(dirname "$0")"
PY="$PWD/../../synth/bin/python"

if [[ "$*" != *--force* ]] && ! pmset -g batt | grep -q "AC Power"; then
  echo "[STOP] Running on battery: connect the power adapter (or use --force)."
  exit 1
fi

passo() {
  local nome=$1; shift
  echo "\n==== $nome ($(date '+%H:%M')) ===="
  caffeinate -dims "$@" 2>&1 | tee -a "$LOG"
  [[ ${pipestatus[1]} -eq 0 ]] || { echo "[ERROR] $nome failed, see $LOG"; exit 1; }
}

esegui() {
  export FINAL_TEST_RESULTS="$1"
  mkdir -p "$1"; LOG="$1/log_$(date '+%Y%m%d_%H%M').txt"
  local L=(); [[ -n "$2" ]] && L=(--limit "$2")
  local FIN="$1_final"

  # 1. preparation
  passo "01 prompts"                       $PY p01_prepare_prompts.py
  passo "02 fold adapters"                 $PY p02_fold_adapters.py
  passo "03 step check"                    $PY p03_step_check.py ${2:-20}
  # 2. choice of the model, on the development set
  passo "04 preliminary development grid"  $PY p04_development_grid.py $L
  passo "05 preliminary parameters"        $PY p05_select_parameters.py
  passo "06 choice of the adapter form"    $PY p06_adapter_selection.py --force $L
  passo "07 grid with the kernel adapter"  $PY p07_kernel_grid.py --force $L
  # 3. test on the 122 sounds
  passo "08 test: direct generation and references"  $PY p08_test_base.py $L
  passo "09 test: methods with the kernel adapter"   $PY p09_test_kernel.py --force $L
  passo "10 ideal condition"               $PY p10_ideal_condition.py $L
  passo "11 random preset, any category"   $PY p11_random_any_category.py    # all 122 sounds, also in the quick run
  passo "12 fixed preset"                  $PY p12_fixed_preset.py           # all 122 sounds, also in the quick run
  passo "13 final results folder"          $PY p13_prepare_results.py
  # 4. analysis, on results_final/
  passo "14 analysis"                      env FINAL_TEST_RESULTS="$FIN" $PY p14_analysis.py
  passo "14 analysis: random preset"       env FINAL_TEST_RESULTS="$FIN" $PY p11_random_any_category.py --analysis-only
  passo "14 analysis: ideal condition"     env FINAL_TEST_RESULTS="$FIN" $PY p10_ideal_condition.py --analysis-only
  passo "15 right description"             env FINAL_TEST_RESULTS="$FIN" $PY p15_right_description.py
  passo "16 tag agreement"                 $PY p16_tag_agreement.py
  passo "17 extra numbers"                 $PY p17_extra_numbers.py
  passo "18 distance from the memory"      $PY p18_memory_distance.py
  passo "19 adapter learning curve"        $PY p19_adapter_curve.py
}

echo "#### QUICK RUN (2 presets) ####"
rm -rf results_quick results_quick_final
esegui "$PWD/results_quick" 2
echo "[OK] quick run completed"
[[ "$*" == *--quick* ]] && exit 0

echo "#### FULL RUN ####"
esegui "$PWD/results" ""
echo "\n[DONE] Results in results_final/analysis/ ($(date '+%H:%M'))"
