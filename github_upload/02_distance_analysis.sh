#!/usr/bin/env bash
# Step 2: distance analysis - distances to the cofactor NADP (NAP/NDP) and to
#         the substrate, taken straight from the structure file.
# Usage:  bash 02_distance_analysis.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

# The structure used here is set by DISTANCE_STRUCTURE: either the crystal
# structure (cofactor only) or one that holds substrate AND cofactor.
ARGS=(--pdb "${DISTANCE_STRUCTURE:-$PDB_CLEAN}"
      --mapping "${DISTANCE_MAPPING:-$WORK_DIR/mapping.csv}"
      --chains "${DISTANCE_CHAINS:-$CHAINS}"
      --ligand-resnames "$LIGAND_RESNAMES"
      --shell1 "$SHELL1" --shell2 "$SHELL2" --out-dir "$WORK_DIR")
if [[ -n "${LIGAND_SPLIT_SIZE:-}" ]]; then
    ARGS+=(--split-by-size "$LIGAND_SPLIT_SIZE")
    echo "ligand groups separated from $LIGAND_SPLIT_SIZE heavy atoms on"
fi
echo "structure: ${DISTANCE_STRUCTURE:-$PDB_CLEAN}"
echo

python3 "$PROJ/scripts/distance_analysis.py" "${ARGS[@]}" \
    | tee "$WORK_DIR/distance_report.txt"

# If substrate and cofactor were separated: set dist_min to whichever of the
# two ligands is closer, so that FIX_WITHIN_DIST applies to BOTH pockets.
if [[ -n "${LIGAND_SPLIT_SIZE:-}" ]]; then
    python3 - "$WORK_DIR/distances.csv" <<'PYEOF'
import csv, sys
p = sys.argv[1]
rows = list(csv.DictReader(open(p)))
if rows and 'dist_substrate' in rows[0]:
    def g(r, k):
        try: return float(r[k])
        except: return None
    chs = [c for c in rows[0] if c.startswith('dist_') and len(c) == 6]
    for r in rows:
        vals = [v for v in (g(r,'dist_substrate'), g(r,'dist_cofactor')) if v is not None]
        m = min(vals) if vals else None
        r['dist_min'] = f'{m:.2f}' if m is not None else ''
        r['dist_max'] = r['dist_min']
        for c in chs: r[c] = r['dist_min']
    with open(p,'w',newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n = sum(1 for r in rows if r['dist_min'] and float(r['dist_min']) <= 5.0)
    print(f"\n[ok] dist_min = nearest ligand (substrate OR cofactor); {n} positions <= 5.0 A")
PYEOF
fi

echo
echo "Result: $WORK_DIR/distances.csv"
echo "Next:  bash 03_constraints.sh"
