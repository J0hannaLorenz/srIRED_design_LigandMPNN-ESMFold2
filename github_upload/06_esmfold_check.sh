#!/usr/bin/env bash
# Step 6: structure check of the designs - pLDDT and Ca-RMSD.
#
# This step does not fold anything itself. It reads the structures produced by
# step 7 (ESMFold2 on the GPU) and measures, for every design, the Ca-RMSD
# against the folded wild type and against chain A of the design structure -
# overall, over the pocket residues only, and over the designable positions
# only.
#
# Usage:  bash 06_esmfold_check.sh
#   ESM_PDB_DIR=<folder>  evaluate structures from somewhere else
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

CHAIN_FASTA="$WORK_DIR/designs_chainA.fasta"
ESM_DIR="$PROJ/esmfold"
EINGANG="${ESM_PDB_DIR:-$ESM_DIR/structures}"
mkdir -p "$ESM_DIR" "$EINGANG"

[[ -f "$WORK_DIR/designs_for_af2.fasta" ]] || {
    echo "[!] $WORK_DIR/designs_for_af2.fasta is missing - run 05_postprocess.sh first"; exit 1; }

# The RMSD is measured on one chain, so "chainA:chainB" is cut down to
# chain A here.
echo "=== building the single-chain FASTA ==="
python3 - "$WORK_DIR/designs_for_af2.fasta" "$CHAIN_FASTA" <<'PYEOF'
import sys
src, dst = sys.argv[1], sys.argv[2]
recs = []
name = None
buf = []
for line in open(src):
    line = line.strip()
    if line.startswith('>'):
        if name:
            recs.append((name, ''.join(buf)))
        name = line[1:]
        buf = []
    elif line:
        buf.append(line)
if name:
    recs.append((name, ''.join(buf)))
with open(dst, 'w') as fh:
    for n, s in recs:
        a = s.split(':')[0]
        fh.write(f">{n}\n")
        for i in range(0, len(a), 60):
            fh.write(a[i:i + 60] + "\n")
print(f"{len(recs)} sequences, {len(recs[0][1].split(':')[0])} residues each -> {dst}")
PYEOF

echo
echo "sequence list : $CHAIN_FASTA"
echo "structures in : $EINGANG"
echo

# mmCIF counts as well: ESMFold2 writes .cif, and looking only for *.pdb
# silently skipped this step even though structures were there.
if [[ "${ESM_FOLD_LOCAL:-no}" != "yes" ]] \
   && ! compgen -G "$EINGANG/*.pdb" >/dev/null \
   && ! compgen -G "$EINGANG/*.cif" >/dev/null; then
    echo "=== no structures yet ==="
    echo "There is no PDB or CIF file in $EINGANG."
    echo
    echo "What to do:"
    echo "  1. fold the sequences: bash 06g_esmfold2_gpu.sh"
    echo "  2. or put structures of your own into $EINGANG,"
    echo "     named after the FASTA entries (WT_5OCM.cif and so on)"
    echo "  3. run this script again"
    echo
    echo "See WORKFLOW.md in the package folder."
    exit 0
fi

echo "=== evaluation ==="
# conda aktivieren, falls vorhanden (torch liegt dort)
# shellcheck disable=SC1091
source "$PROJ/scripts/activate_env.sh"

# Collect the arguments in an array. The last switch used to sit in a
# command substitution, whose output is split on spaces, and
# ein Pfad mit Leerzeichen im Namen zerfiel dabei in Bruchstuecke.
ARGS=(--fasta "$CHAIN_FASTA"
      --out-dir "$ESM_DIR"
      --reference "${ESM_TEMPLATE_REFERENCE:-$PDB_CLEAN}"
      --wt-reference "${ESM_WT_REFERENCE:-}"
      --reference-chain "${CHAINS%%,*}"
      --reference-offset "${ESM_REF_OFFSET:-2}"
      --constraints "$WORK_DIR/constraints.csv"
      --distances "$WORK_DIR/distances.csv"
      --device "${ESM_DEVICE:-mps}"
      --chunk-size "${ESM_CHUNK_SIZE:-64}")
if [[ "${ESM_FOLD_LOCAL:-no}" == "yes" ]]; then
    ARGS+=(--fold-local)
else
    ARGS+=(--pdb-dir "$EINGANG")
fi

python3 "$PROJ/scripts/esmfold_check.py" "${ARGS[@]}"

echo
echo "Results:"

echo "  $ESM_DIR/RESULTS.md        table with pLDDT and RMSD"
echo "  $WORK_DIR/esmfold_rmsd.tsv  the same numbers as a table"
