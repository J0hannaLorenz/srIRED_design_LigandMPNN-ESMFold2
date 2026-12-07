#!/usr/bin/env bash
# Step 4: sequence design with LigandMPNN, with the ligands in context.
#
# The mutations are identical in chain A and chain B, because every designable
# position is coupled to its partner position in the other chain through
# --symmetry_residues (groups "A123,B1123|...", weights 0.5/0.5).
# All fixed positions go into --fixed_residues, each with the label of both
# chains.
#
# Usage:  bash 04_run_ligandmpnn.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for f in fixed_residues.txt symmetry_residues.txt symmetry_weights.txt; do
    [[ -s "$WORK_DIR/$f" ]] || { echo "[!] $WORK_DIR/$f is missing or empty - run 03_constraints.sh first"; exit 1; }
done
[[ -f "$LIGANDMPNN_DIR/run.py" ]] || { echo "[!] run.py not found: $LIGANDMPNN_DIR"; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "[!] checkpoint not found: $CHECKPOINT"; exit 1; }

FIXED_RESIDUES="$(cat "$WORK_DIR/fixed_residues.txt")"
SYMMETRY_RESIDUES="$(cat "$WORK_DIR/symmetry_residues.txt")"
SYMMETRY_WEIGHTS="$(cat "$WORK_DIR/symmetry_weights.txt")"

echo "fixed residue labels : $(wc -w <<< "$FIXED_RESIDUES")"
echo "symmetry groups      : $(tr '|' '\n' <<< "$SYMMETRY_RESIDUES" | grep -c .)"
echo "structure            : $PDB_CLEAN"
echo

# activate conda if it is there
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" || {
        echo "[!] the conda environment '$CONDA_ENV' does not exist."
        echo "    LigandMPNN needs its own environment because it pins"
        echo "    torch==2.2.1, which the ESMFold2 environment cannot provide."
        echo "    Create it with:  bash setup.sh"
        exit 1; }
    echo "conda env: $CONDA_DEFAULT_ENV"
fi

# choose how the two chains are coupled
if [[ "${DIMER_MODE:-symmetry}" == "homo" ]]; then
    DIMER_ARGS=(--homo_oligomer 1)
    echo "dimer coupling: --homo_oligomer 1"
else
    DIMER_ARGS=(--symmetry_residues "$SYMMETRY_RESIDUES"
                --symmetry_weights "$SYMMETRY_WEIGHTS")
    echo "dimer coupling: explicit symmetry groups"
fi
echo

cd "$LIGANDMPNN_DIR"

for T in $TEMPERATURES; do
    # One folder per temperature AND seed, so that a new run does not
    # overwrite the sequences of the previous one but sits beside them.
    RUN_OUT="$OUT_DIR/5ocm_T${T}_seed${SEED}"
    echo "=== LigandMPNN, temperature $T -> $RUN_OUT ==="
    python run.py \
        --model_type "$MODEL_TYPE" \
        --checkpoint_ligand_mpnn "$CHECKPOINT" \
        --pdb_path "$PDB_CLEAN" \
        --out_folder "$RUN_OUT" \
        --seed "$SEED" \
        --temperature "$T" \
        --batch_size "$BATCH_SIZE" \
        --number_of_batches "$NUMBER_OF_BATCHES" \
        --chains_to_design "$CHAINS" \
        --fixed_residues "$FIXED_RESIDUES" \
        "${DIMER_ARGS[@]}" \
        --ligand_mpnn_use_atom_context 1 \
        --ligand_mpnn_use_side_chain_context 1 \
        --fasta_seq_separation ":" \
        --save_stats 1 \
        --file_ending "_T${T}_seed${SEED}"
done

echo
echo "output under $OUT_DIR/5ocm_T*/seqs/ (FASTA) and /backbones/ (PDB)."
echo "Next:  bash 05_postprocess.sh"
