#!/usr/bin/env bash
# Step 7: folding with ESMFold2 locally on an NVIDIA GPU.
#
# No quota and no queue, but it needs a card with at least 20 GB of VRAM.
# Without such a card the script stops with a clear message; the sequences
# from step 5 are kept and can be folded on another machine later.
#
# Once, on the GPU machine:  bash scripts/gpu_setup.sh  (or bash setup.sh)
# Usage:  bash 06g_esmfold2_gpu.sh [other-fasta]
set -euo pipefail
# Remember an input set given from outside BEFORE config.sh fills in its own
# default, so that a deliberate choice is not overwritten.
INPUT_GIVEN="${ESMFOLD2_INPUT:-}"
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

INPUT="${1:-${INPUT_GIVEN:-$WORK_DIR/designs_chainA.fasta}}"
OUT="${ESMFOLD2_OUT:-$PROJ/esmfold/structures}"
mkdir -p "$OUT"

# Build the single-chain FASTA - and build it again when further designs have
# been added since. Only checking whether the file exists would be wrong:
# after a second generation run the new sequences would silently never be
# folded.
REWRITE=0
if [[ ! -f "$INPUT" ]]; then
    REWRITE=1
elif [[ "$INPUT" == "$WORK_DIR/designs_chainA.fasta" \
        && -f "$WORK_DIR/designs_for_af2.fasta" \
        && "$WORK_DIR/designs_for_af2.fasta" -nt "$INPUT" ]]; then
    REWRITE=1
    echo "=== designs have been added - rebuilding the input list ==="
fi
if [[ "$REWRITE" -eq 1 ]]; then
    [[ -f "$WORK_DIR/designs_for_af2.fasta" ]] || {
        echo "[!] $WORK_DIR/designs_for_af2.fasta missing - run 05_postprocess.sh first"; exit 1; }
    echo "=== building the single-chain FASTA ==="
    python3 - "$WORK_DIR/designs_for_af2.fasta" "$INPUT" <<'PYEOF'
import sys
src, dst = sys.argv[1], sys.argv[2]
recs, name, buf = [], None, []
for line in open(src):
    line = line.strip()
    if line.startswith('>'):
        if name: recs.append((name, ''.join(buf)))
        name, buf = line[1:], []
    elif line: buf.append(line)
if name: recs.append((name, ''.join(buf)))
with open(dst, 'w') as fh:
    for n, s in recs:
        fh.write(f">{n}\n{s.split(':')[0]}\n")
print(f"{len(recs)} sequences -> {dst}")
PYEOF
fi

echo "input  : $INPUT  ($(grep -c '^>' "$INPUT") sequences)"
echo "output : $OUT"
echo

# shellcheck disable=SC1091
source "$PROJ/scripts/activate_env.sh"
echo "python: $(command -v python3)"

ARGS=(--fasta "$INPUT"
      --out-dir "$OUT"
      --model "${ESMFOLD2_MODEL:-biohub/ESMFold2-Fast}"
      --device "${ESMFOLD2_DEVICE:-cuda}"
      --esmc-precision "${ESMFOLD2_PRECISION:-fp8}"
      --num-loops "${ESMFOLD2_NUM_LOOPS:-3}"
      --num-sampling-steps "${ESMFOLD2_NUM_SAMPLING_STEPS:-50}"
      --cofactor-ccd "${ESMFOLD2_COFACTOR_CCD:-NDP}"
      --substrate-smiles "${ESMFOLD2_SUBSTRATE_SMILES:-CC1=NCCC1}"
      --folds "${ESMFOLD2_FOLDS:-1}"
      --sample-batch-size "${ESMFOLD2_SAMPLE_BATCH:-5}")
[[ "${ESMFOLD2_DIMER:-yes}"  == "yes" ]] || ARGS+=(--monomer)
[[ "${ESMFOLD2_POCKET:-yes}" == "yes" ]] || ARGS+=(--no-pocket)
# The PAE matrix is needed for ipSAE and is gone once the fold is finished,
# so it has to be written during the run or never. Written as an if, not as
# "[[ ... ]] && ARGS+=(...)": with set -e a false condition on the last
# command of that form would end the script.
if [[ "${ESMFOLD2_SAVE_PAE:-yes}" == "yes" ]]; then
    ARGS+=(--save-pae)
fi

python3 "$PROJ/scripts/esmfold2_gpu.py" "${ARGS[@]}"

echo
echo "Next:  bash 06_esmfold_check.sh   and   bash 07_select.sh"
