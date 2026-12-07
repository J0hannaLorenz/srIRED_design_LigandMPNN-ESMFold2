#!/usr/bin/env bash
# The whole run in one command: design the sequences here, fold them on
# modal.com, evaluate them here.
#
#   bash START_EVERYTHING.sh                    1000 sequences, 100 folds each
#   bash START_EVERYTHING.sh 1000 5             1000 sequences, 5 folds each
#   bash START_EVERYTHING.sh 50 5               a small trial
#
# It asks before the step that costs money, and prints what that step would
# submit, so nothing is spent by accident. Everything before and after is
# free and runs on this computer.
#
# Needs, once: a modal.com account and
#   modal token set --token-id <yours> --token-secret <yours> --profile=<name>
#   modal profile activate <name>
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SEQUENCES="${1:-1000}"
FOLDS="${2:-100}"

step(){ printf '\n\033[1m=== %s ===\033[0m  (%s)\n' "$1" "$(date +%H:%M:%S)"; }
stop(){ printf '\n\033[31m[!] %s\033[0m\n' "$1"; exit 1; }

step "0. What this will do"
echo "  design      : $SEQUENCES sequences, on this computer"
echo "  fold        : $FOLDS times each, on modal.com"
echo "  evaluate    : RMSD, pLDDT, substrate geometry, ranked table, here"
echo
command -v modal >/dev/null 2>&1 \
  || stop "modal is not installed. In the environment you use: pip install modal"
PROFILE="$(modal profile current 2>/dev/null)"
if [[ -z "$PROFILE" ]]; then
    stop "modal is installed but no profile is active. Set your token once:
    modal token set --token-id <yours> --token-secret <yours> --profile=<name>
    modal profile activate <name>
    See modal/MODAL.md. The token belongs in ~/.modal.toml, never in this folder."
fi
echo "  modal       : profile '$PROFILE'"

step "1. Designing the sequences (on this computer)"
bash run.sh --sequences "$SEQUENCES" || stop "the design run failed - see the log in logs/"

step "2. What the folding would submit (nothing is submitted yet)"
python3 modal/fold_on_modal.py --folds "$FOLDS" \
  || stop "the dry run failed - fix that before spending anything"

step "3. Your decision"
echo "The next step runs on modal.com and costs GPU time."
echo "A small trial first is the cheaper way to find errors:"
echo "    modal run modal/fold_on_modal.py --limit 5 --folds 5"
echo
read -r -p "Submit the full folding run now? [yes/no] " answer
case "$answer" in
    yes|YES|y|Y|ja|j) ;;
    *) echo
       echo "Stopped - nothing was submitted. The sequences are designed and"
       echo "stay here. When you want to fold them:"
       echo "    modal run modal/fold_on_modal.py --folds $FOLDS"
       echo "and afterwards:"
       echo "    bash 06_esmfold_check.sh && bash 07_select.sh"
       exit 0 ;;
esac

step "4. Folding on modal.com"
modal run modal/fold_on_modal.py --folds "$FOLDS" \
  || stop "the folding failed. Finished designs are kept - run this again and it continues."

step "5. RMSD and pLDDT (on this computer)"
bash 06_esmfold_check.sh || stop "the evaluation failed"

step "6. The ranked table"
bash 07_select.sh || stop "the selection failed"

step "Done"
echo "  esmfold/SELECTION.md    the ranked table, with the recommendation"
echo "  work/selection.tsv      the same as a table"
echo "  work/replicate_values/  all $FOLDS value pairs per design"
echo "  work/modal_picks.tsv    which crowd each design's structure came from"
