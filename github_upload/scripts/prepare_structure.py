#!/usr/bin/env python3
"""
Step 0 - prepare the input structure for LigandMPNN.

Keeps the chains you want and the cofactor molecules, removes water and
(optionally) all other heteroatoms. The residue numbers are NOT changed -
the mapping from step 1 and the fixed_residues strings refer
sich genau auf diese Nummern.

Beispiel:
  python3 prepare_structure.py --pdb 5ocm.pdb --chains A,F \
      --keep-het NAP,NDP,MG,ZN --out 5ocm_AF_NAP.pdb
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import AA3TO1, DEFAULT_LIGANDS, NON_POLYMER_SKIP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--chains", default="A,F")
    ap.add_argument("--keep-het", default=",".join(DEFAULT_LIGANDS),
                    help="heteroatom residues to keep")
    ap.add_argument("--keep-hydrogens", action="store_true")
    ap.add_argument("--keep-altloc", default="A")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    chains = {c.strip() for c in args.chains.split(",") if c.strip()}
    keep_het = {h.strip().upper() for h in args.keep_het.split(",") if h.strip()}

    kept, dropped = {}, {}
    out_lines, first_model = [], True
    with open(args.pdb, errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                if not first_model:
                    break
                first_model = False
                continue
            if rec == "ENDMDL":
                break
            if rec in ("ATOM  ", "HETATM"):
                resname = line[17:20].strip().upper()
                chain = line[21]
                altloc = line[16]
                element = line[76:78].strip().upper()
                if chain not in chains:
                    dropped[f"chain {chain}"] = dropped.get(f"chain {chain}", 0) + 1
                    continue
                if altloc.strip() and altloc != args.keep_altloc:
                    continue
                if not args.keep_hydrogens and element in ("H", "D"):
                    continue
                is_protein = resname in AA3TO1
                if not is_protein:
                    if resname in NON_POLYMER_SKIP or resname not in keep_het:
                        dropped[resname] = dropped.get(resname, 0) + 1
                        continue
                kept[resname] = kept.get(resname, 0) + 1
                out_lines.append(line.rstrip("\n"))
            elif rec in ("TER   ", "SSBOND", "LINK  ", "SEQRES", "HEADER",
                         "TITLE ", "CRYST1"):
                if rec in ("TER   ",):
                    if line[21:22] in chains:
                        out_lines.append(line.rstrip("\n"))
                else:
                    out_lines.append(line.rstrip("\n"))
    out_lines.append("END")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(out_lines) + "\n")

    prot = sum(v for k, v in kept.items() if k in AA3TO1)
    print(f"[ok] written: {args.out}")
    print(f"  Protein-Atome: {prot}")
    het = {k: v for k, v in kept.items() if k not in AA3TO1}
    print(f"  behaltene Heteroatome: "
          + (", ".join(f"{k}({v})" for k, v in sorted(het.items())) or "none"))
    if not het:
        print("  [!] no cofactor in the output - LigandMPNN would then "
              "keinen Ligandenkontext. Pruefen Sie --keep-het.")
    big = {k: v for k, v in dropped.items() if not k.startswith("chain ")}
    print(f"  entfernt: "
          + (", ".join(f"{k}({v})" for k, v in sorted(big.items(),
                                                      key=lambda x: -x[1])[:12])
             or "nichts"))


if __name__ == "__main__":
    main()
