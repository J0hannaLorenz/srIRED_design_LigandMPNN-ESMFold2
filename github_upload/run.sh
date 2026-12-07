#!/usr/bin/env bash
# One command: generate sequences, fold them with ESMFold2 on the GPU and
# produce the ranked table.
#
# The intended full run - 1000 sequences, each folded 100 times:
#
#   bash run.sh --sequences 1000 --folds 100
#
# That is 100 000 structures, roughly 10 hours of GPU time - the replicates of
# one sequence come from a single pass through the model, so 100 folds cost
# one full fold plus 99 cheap diffusion samples. Start smaller with --folds 5
# to see the whole pipeline work; a later run only computes what is missing.
#
#   bash run.sh                                 defaults: 100 sequences, 1 fold, T 0.2
#   bash run.sh --sequences 1000 --fresh        1000 FURTHER, new designs
#   bash run.sh --seed 111                      repeat a run exactly
#
# The five settings you are most likely to change, all optional:
#
#   --sequences N     how many designs to generate        (default 100)
#   --folds N         how often to fold each design       (default 1)
#   --temperature T   sampling temperature of LigandMPNN  (default 0.2)
#   --plddt X         minimum pLDDT a design must reach   (default 0.90)
#   --rmsd X          maximum Ca-RMSD against the WT, A   (default 0.56)
#
# Example with all five:
#   bash run.sh --sequences 1000 --folds 5 --temperature 0.2 --plddt 0.90 --rmsd 0.56
#
# About --folds: ESMFold2 is stochastic, so folding one sequence several
# times (each with its own seed) shows how reproducible its structure is.
# Step 8 then clusters the replicates, weights each cluster by its size and
# keeps the replicate closest to the weighted mean. Folding time scales
# directly with this number, so start small.
#
# After an interruption just run it again: sequences and structures that are
# already there are skipped. Nothing is ever deleted.
#
# About the seed: the same seed gives exactly the same sequences. Without
# --seed every new run picks a seed that has not been used yet, so that
# genuinely new sequences are produced. Used seeds are in work/used_seeds.txt.
#
# Once, before the first run:  bash setup.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SEQUENCES=100
FOLDS=1
TEMP="0.2"
PLDDT=""
RMSD=""
GENERATE_FRESH=0
SEED_WANTED=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        # The older German spellings still work, so earlier notes keep working.
        --sequences|--count|--anzahl)  SEQUENCES="$2"; shift 2 ;;
        --folds)                       FOLDS="$2"; shift 2 ;;
        --temperature|--temperatur)    TEMP="$2"; shift 2 ;;
        --plddt)                       PLDDT="$2"; shift 2 ;;
        --rmsd)                        RMSD="$2"; shift 2 ;;
        --fresh|--new|--neu)           GENERATE_FRESH=1; shift ;;
        --seed)                        SEED_WANTED="$2"; shift 2 ;;
        -h|--help)
             sed -n "2,40p" "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[!] unknown option: $1"; echo "    bash run.sh --help"; exit 1 ;;
    esac
done

mkdir -p logs
LOG="logs/run_$(date +%Y-%m-%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

step(){ printf '\n\033[1m=== %s ===\033[0m  (%s)\n' "$1" "$(date +%H:%M:%S)"; }
fail(){ printf '\n\033[31m[!] Stopped at step %s: %s\033[0m\n' "$1" "$2"
        echo "    Log: $LOG"
        echo "    After fixing it, just run 'bash run.sh' again -"
        echo "    finished sequences and structures are skipped."
        exit 1; }

export TEMPERATURES="$TEMP"
export ESMFOLD2_FOLDS="$FOLDS"
[[ -n "$PLDDT" ]] && export FILTER_PLDDT="$PLDDT"
[[ -n "$RMSD"  ]] && export FILTER_RMSD="$RMSD"
START_ALL=$(date +%s)

step "0. Checking the installation"
source ./config.sh
echo "folder      : $PROJ"
N_TEMP=$(echo "$TEMP" | wc -w | tr -d ' ')
echo "sequences   : $SEQUENCES"
echo "folds each  : $FOLDS$( [[ "$FOLDS" -gt 1 ]] && echo "  (consensus step 8 will run)" )"
echo "temperature : $TEMP$( [[ "$N_TEMP" -gt 1 ]] && echo "  (several - this package is meant for 0.2)" )"
echo "pLDDT min   : ${FILTER_PLDDT:-0.90}"
echo "RMSD max    : ${FILTER_RMSD:-0.56} A"
echo "log         : $LOG"
[[ -f "$LIGANDMPNN_DIR/run.py" ]] || fail 0 "LigandMPNN missing in $LIGANDMPNN_DIR - run: bash setup.sh"
[[ -f "$CHECKPOINT" ]]           || fail 0 "model weights missing: $CHECKPOINT - run: bash setup.sh"
[[ -f "$PDB_CLEAN" ]]            || fail 0 "design structure missing: $PDB_CLEAN"
# Activate the environment setup.sh created - conda or a plain virtualenv.
# shellcheck disable=SC1091
source "$PROJ/scripts/activate_env.sh"
python3 -c "import numpy" 2>/dev/null \
    || fail 0 "the Python environment ${ESMFOLD2_CONDA_ENV:-esmfold2_env} is missing or incomplete - run: bash setup.sh"
echo "python      : $(command -v python3)"
HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
    HAS_GPU=1
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/GPU         : /'
else
    echo "GPU         : none found - only sequences will be generated"
fi
if [[ "$FOLDS" -gt 1 && "$HAS_GPU" -eq 1 ]]; then
    echo
    echo "note: $SEQUENCES designs x $FOLDS folds = $(( SEQUENCES * FOLDS )) structures."
    echo "      The replicates of a sequence come from ONE pass through the model"
    echo "      (batches of ${ESMFOLD2_SAMPLE_BATCH:-5} diffusion samples), so the cost is roughly"
    echo "      one full fold plus a cheap sample each, not $FOLDS full folds."
    echo "      Estimate: $(python3 -c "
seqs, folds = $SEQUENCES, $FOLDS
trunk, sample = 2.0, 0.35          # seconds: one pass, one extra sample
h = seqs * (trunk + (folds - 1) * sample) / 3600
print(f'{h:.1f} hours of GPU time (was {seqs*folds*trunk/3600:.1f} h with separate folds)')")"
fi

if [[ ! -s "$WORK_DIR/mapping.csv" ]]; then
    step "1. Residue mapping"; bash 01_prepare_and_map.sh >/dev/null || fail 1 "mapping failed"
fi
step "2. Distances to cofactor and substrate"
bash 02_distance_analysis.sh 2>&1 | grep -E "positions <=|^Result" || fail 2 "distance analysis failed"
if [[ ! -s "$WORK_DIR/conservation.csv" ]]; then
    step "2b. Conservation"; bash 02b_conservation.sh >/dev/null || fail 2b "conservation failed"
fi
step "3. Fixed and designable positions"
bash 03_constraints.sh 2>&1 | grep -E "fixed \(positions|designable \(positions" || fail 3 "constraints failed"

# Resuming, or a new run?
#   Existing designs are counted. If there are enough for --sequences and
#   --fresh is not given, NOTHING is generated - the run only resumes folding
#   and evaluation. Otherwise the missing amount (or, with --fresh, the full
#   amount) is generated IN ADDITION, using a new seed.
SEQ_HAVE=0
if [[ -s "$WORK_DIR/designs.tsv" ]]; then
    SEQ_HAVE=$(( $(grep -c . "$WORK_DIR/designs.tsv") - 1 ))
fi
SEED_FILE="$WORK_DIR/used_seeds.txt"
if [[ "$SEQ_HAVE" -ge "$SEQUENCES" && "$GENERATE_FRESH" -eq 0 ]]; then
    step "4./5. Sequences are already there"
    echo "$SEQ_HAVE designs in $WORK_DIR/designs.tsv - nothing is generated,"
    echo "the run only continues folding and evaluating (resume)."
    echo "For FURTHER, new sequences:  bash run.sh --sequences $SEQUENCES --fresh"
    SEED_USED="none (nothing generated)"
else
    if [[ "$GENERATE_FRESH" -eq 1 ]]; then
        TO_GENERATE="$SEQUENCES"
    else
        TO_GENERATE=$(( SEQUENCES - SEQ_HAVE ))
    fi
    if [[ -n "$SEED_WANTED" ]]; then
        SEED="$SEED_WANTED"
        echo "Seed $SEED as requested - this produces exactly the same sequences"
        echo "as an earlier run with that seed."
    elif [[ -s "$SEED_FILE" ]]; then
        LAST=$(grep -Eo '^[0-9]+' "$SEED_FILE" | sort -n | tail -1)
        SEED=$(( ${LAST:-110} + 1 ))
    else
        SEED=111
    fi
    export SEED
    export NUMBER_OF_BATCHES="$TO_GENERATE"
    step "4. Generating sequences with LigandMPNN"
    PER=1.9; [[ "$HAS_GPU" -eq 1 ]] && PER=0.4
    echo "already present : $SEQ_HAVE designs"
    echo "to generate now : $TO_GENERATE"
    echo "seed            : $SEED$( [[ -n "$SEED_WANTED" ]] && echo " (given)" || echo " (automatic, not used before)" )"
    echo "estimated $(python3 -c "print(f'{$TO_GENERATE*$PER/60:.0f}')") minutes"
    S=$(date +%s)
    bash 04_run_ligandmpnn.sh > "logs/04_ligandmpnn.log" 2>&1 || fail 4 "LigandMPNN failed, see logs/04_ligandmpnn.log"
    echo "done in $(( ($(date +%s)-S)/60 )) min $(( ($(date +%s)-S)%60 )) s"
    printf '%s\t%s\tT=%s\tnew=%s\n' "$SEED" "$(date '+%Y-%m-%d %H:%M')" "$TEMP" "$TO_GENERATE" >> "$SEED_FILE"
    SEED_USED="$SEED"
    step "5. Post-processing"
    bash 05_postprocess.sh 2>&1 | grep -E "^\[ok\] names" || fail 5 "post-processing failed"
    echo "unique designs in total: $(( $(grep -c . "$WORK_DIR/designs.tsv") - 1 ))"
fi

if [[ "$HAS_GPU" -eq 0 ]]; then
    step "Sequences are ready - the folding runs elsewhere"
    echo "The sequences are in $WORK_DIR/designs_for_af2.fasta."
    echo
    echo "Two ways to fold them:"
    echo
    echo "  1. On modal.com (no GPU of your own needed):"
    echo "       pip install modal && modal token new      # once"
    echo "       modal run modal/fold_on_modal.py --limit 5 --folds 5   # test"
    echo "       modal run modal/fold_on_modal.py --folds $FOLDS"
    echo "     See modal/MODAL.md."
    echo
    echo "  2. On a machine with an NVIDIA GPU: copy this folder there and"
    echo "     run 'bash run.sh' again - it will then only fold."
    echo
    echo "Afterwards, back here:"
    echo "  after modal.com   : bash 06_esmfold_check.sh && bash 07_select.sh"
    echo "                      (modal.com already picked one structure per design)"
    echo "  after a local GPU : bash 06c_consensus.sh first, then those two"
    echo "                      (the replicates are here and still need condensing)"
    exit 0
fi

if [[ "$FOLDS" -gt 1 ]]; then
    step "6. Folding with ESMFold2 on the GPU ($FOLDS replicates per design)"
    ESMFOLD2_OUT="$ESMFOLD2_REPLICATE_DIR" bash 06g_esmfold2_gpu.sh || fail 6 "folding failed"
    step "6c. Consensus over the replicates"
    bash 06c_consensus.sh || fail 6c "consensus failed"
else
    step "6. Folding with ESMFold2 on the GPU"
    bash 06g_esmfold2_gpu.sh || fail 6 "folding failed"
fi
step "7. RMSD and pLDDT"
bash 06_esmfold_check.sh 2>&1 | tail -6 || fail 7 "evaluation failed"
step "8. Selecting the best designs"
bash 07_select.sh 2>&1 | tail -16 || fail 8 "selection failed"

step "Summary"
echo "temperature $TEMP, seed ${SEED_USED:-?}, $FOLDS fold(s) per design,"
echo "pLDDT > ${FILTER_PLDDT:-0.90}, RMSD < ${FILTER_RMSD:-0.56} A,"
echo "model $(basename "${CHECKPOINT:-?}")"
[[ -s "$SEED_FILE" ]] && echo "seeds used so far: $(grep -Eo '^[0-9]+' "$SEED_FILE" | tr '\n' ' ')"
python3 - <<'PY'
import csv, os, glob
designs = sum(1 for _ in open('work/designs.tsv')) - 1
cif = len(glob.glob('esmfold/structures/*.cif'))
if os.path.exists('work/selection.tsv'):
    r = list(csv.DictReader(open('work/selection.tsv'), delimiter='\t'))
    best = [x for x in r if x['passed'] == 'yes']
    print(f"designs generated   : {designs}")
    print(f"structures evaluated: {cif}")
    print(f"pass all criteria   : {len(best)} of {len(r)}")
    if best:
        print("\nTop ten (closeness to the wild-type hydride distance):")
        print(f"  {'design':<24}{'hydride':>8}{'N10':>7}{'pLDDT':>8}{'RMSD':>7}")
        for x in best[:10]:
            print(f"  {x['name']:<24}{x['hydride']:>8}{x['n10_d172']:>7}"
                  f"{x['plddt']:>8}{x['rmsd_wt']:>7}")
else:
    print(f"designs generated: {designs} | structures: {cif}")
PY
echo
echo "Total time: $(( ($(date +%s)-START_ALL)/60 )) minutes"
echo "Log       : $LOG"
echo
echo "Results:"
echo "  esmfold/SELECTION.md    the ranked table with all columns"
echo "  work/selection.tsv      the same table as tab-separated values"
echo "  esmfold/RESULTS.md      pLDDT and RMSD per design"
echo "  esmfold/structures/     the structure used per design (mmCIF)"
[[ "$FOLDS" -gt 1 ]] && echo "  work/consensus.tsv      clusters and spread over the replicates"
echo "  work/designs.tsv        all sequences with their numbers"
echo "  work/design_names.tsv   which name belongs to which sequence"
echo "  work/used_seeds.txt     which seeds have been run"
