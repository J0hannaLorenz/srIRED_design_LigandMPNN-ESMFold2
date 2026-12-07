#!/usr/bin/env python3
"""Step 5 - evaluate the designs, drop duplicates, give them stable names.

Reads the FASTA files from the LigandMPNN output, splits each sequence at the
chain separator, translates every mutation back into the PDB numbering of
both chains and checks:

  * are both chains mutated identically? (the symmetry check)
  * is no fixed position - catalytic or first shell - changed?
  * how many mutations per design, and what is its confidence?

Writes:
  designs.tsv              one row per unique design
  design_names.tsv         which name belongs to which sequence
  designs_for_af2.fasta    the same sequences renamed for folding, with the
                           wild type as the first entry
  mutation_counts.tsv      how often each position was mutated, and to what
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import parse_pdb, read_csv, read_fasta, write_fasta  # noqa: E402


def parse_header(h):
    out = {"raw": h}
    first = True
    for part in h.split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
        elif first:
            out["name"] = part
        first = False
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--constraints", default=None)
    ap.add_argument("--seqs-dir", required=True,
                    help="folder holding the .fa files from LigandMPNN")
    ap.add_argument("--chains", default="A,F")
    ap.add_argument("--separator", default=":",
                    help="chain separator in the output FASTA (default ':')")
    ap.add_argument("--max-mutations", type=int, default=None,
                    help="drop designs with more mutations per chain than this")
    ap.add_argument("--out-dir", default="work")
    args = ap.parse_args()

    chains = [c.strip() for c in args.chains.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    st = parse_pdb(args.pdb)
    labels = {ch: [r.label for r in st.protein.get(ch, [])] for ch in chains}
    wt_chain = {ch: st.chain_sequence(ch) for ch in chains}

    mapping = read_csv(args.mapping)
    fasta_of = {}
    for row in mapping:
        for ch in chains:
            if row.get(f"{ch}_label"):
                fasta_of[row[f"{ch}_label"]] = int(row["fasta_index"])

    fixed_labels = set()
    core_labels = set()
    if args.constraints:
        for row in read_csv(args.constraints):
            if row["status"] == "fixed":
                for ch in chains:
                    if row.get(f"{ch}_label"):
                        fixed_labels.add(row[f"{ch}_label"])
                        if any(w in ("catalytic", "first_shell")
                               for w in row["reason"].split("|")):
                            core_labels.add(row[f"{ch}_label"])

    files = sorted(glob.glob(os.path.join(args.seqs_dir, "*.fa")) +
                   glob.glob(os.path.join(args.seqs_dir, "*.fasta")))
    if not files:
        raise SystemExit(f"no .fa files in {args.seqs_dir}")
    print(f"{len(files)} FASTA file(s) found")

    designs, seen_seq, native_seq = [], {}, None
    for path in files:
        recs = read_fasta(path)
        for ri, (header, seq) in enumerate(recs):
            info = parse_header(header)
            parts = seq.split(args.separator) if args.separator in seq else [seq]
            if len(parts) != len(chains):
                # chains without a separator: cut by the WT chain lengths
                if sum(len(wt_chain[c]) for c in chains) == len(seq):
                    parts, pos = [], 0
                    for ch in chains:
                        parts.append(seq[pos:pos + len(wt_chain[ch])])
                        pos += len(wt_chain[ch])
                else:
                    print(f"[!] {os.path.basename(path)} Record {ri}: "
                          f"{len(parts)} Segmente statt {len(chains)} - "
                          f"skipped. Hint: pass --fasta_seq_separation ':' "
                          f"or evaluate the .pdb outputs instead.")
                    continue
            per_chain = dict(zip(chains, parts))
            if "id" not in info and ri == 0:
                native_seq = per_chain
                continue

            muts = {ch: [] for ch in chains}
            bad_fixed, ok_len = [], True
            for ch in chains:
                wt = (native_seq or wt_chain)[ch]
                de = per_chain[ch]
                if len(wt) != len(de):
                    ok_len = False
                    continue
                for i, (a, b) in enumerate(zip(wt, de)):
                    if a != b:
                        lab = labels[ch][i] if i < len(labels[ch]) else f"{ch}?{i}"
                        muts[ch].append((lab, a, b, fasta_of.get(lab, "")))
                        if lab in fixed_labels:
                            bad_fixed.append(f"{lab}:{a}->{b}")
            if not ok_len:
                print(f"[!] lengths do not match: {header[:60]} - skipped")
                continue

            # symmetry check through fasta_index
            sets = {ch: {(m[3], m[2]) for m in muts[ch]} for ch in chains}
            symmetric = len({frozenset(s) for s in sets.values()}) == 1
            n_mut = max(len(muts[ch]) for ch in chains)
            if args.max_mutations is not None and n_mut > args.max_mutations:
                continue

            key = args.separator.join(per_chain[ch] for ch in chains)
            if key in seen_seq:
                seen_seq[key]["n_duplicates"] += 1
                continue

            rec = {
                "source_file": os.path.basename(path),
                "id": info.get("id", str(ri)),
                "T": info.get("T", ""),
                "seed": info.get("seed", ""),
                "overall_confidence": info.get("overall_confidence", ""),
                "ligand_confidence": info.get("ligand_confidence", ""),
                "seq_rec": info.get("seq_rec", ""),
                "n_mutations": n_mut,
                "symmetric_chains": int(symmetric),
                "violates_fixed": ";".join(bad_fixed),
                "mutations_fasta": ";".join(
                    f"{m[1]}{m[3]}{m[2]}" for m in muts[chains[0]]),
                **{f"mutations_{ch}_pdb": ";".join(
                    f"{m[1]}{m[0][len(ch):]}{m[2]}" for m in muts[ch])
                   for ch in chains},
                "n_duplicates": 1,
                "sequence": key,
            }
            seen_seq[key] = rec
            designs.append(rec)

    if not designs:
        raise SystemExit("no designs left - check the filters.")

    designs.sort(key=lambda r: (-float(r["overall_confidence"] or 0),
                                r["n_mutations"]))

    # Fix the names. The order above follows the confidence, so when a new
    # run is added it shifts, and d0066 would suddenly be a different
    # sequence from the already folded structure d0066.cif. design_names.tsv
    # therefore records which name belongs to which sequence; new sequences
    # get the next free
    # Nummer, bestehende behalten ihre.
    import re as _re
    reg_pfad = os.path.join(args.out_dir, "design_names.tsv")
    reg, frei = {}, 1
    if os.path.exists(reg_pfad):
        for line in open(reg_pfad):
            teile = line.rstrip("\n").split("\t")
            if len(teile) >= 2 and teile[0] != "sequenz":
                reg[teile[0]] = teile[1]
        nummern = [int(m.group(1)) for n in reg.values()
                   if (m := _re.search(r"_d(\d+)_", n))]
        frei = max(nummern) + 1 if nummern else 1
    neu = 0
    for r in designs:
        name = reg.get(r["sequence"])
        if name is None:
            name = f"5ocm_d{frei:04d}_nmut{r['n_mutations']}"
            reg[r["sequence"]] = name
            frei += 1
            neu += 1
        r["design_name"] = name
    with open(reg_pfad, "w") as fh:
        fh.write("sequenz\tname\n")
        for seq, name in reg.items():
            fh.write(f"{seq}\t{name}\n")
    print(f"[ok] names: {len(designs)} designs, {neu} of them newly named "
          f"-> {reg_pfad}")

    fields = ["design_name", "source_file", "id", "T", "seed", "overall_confidence",
              "ligand_confidence", "seq_rec", "n_mutations", "symmetric_chains",
              "violates_fixed", "mutations_fasta"] + \
             [f"mutations_{ch}_pdb" for ch in chains] + \
             ["n_duplicates", "sequence"]
    out_tsv = os.path.join(args.out_dir, "designs.tsv")
    with open(out_tsv, "w") as fh:
        fh.write("\t".join(fields) + "\n")
        for r in designs:
            fh.write("\t".join(str(r.get(f, "")) for f in fields) + "\n")
    print(f"[ok] written: {out_tsv} ({len(designs)} unique designs)")

    write_fasta(os.path.join(args.out_dir, "designs_dedup.fasta"),
                [(f"design_{i:04d}|T={r['T']}|nmut={r['n_mutations']}|"
                  f"conf={r['overall_confidence']}", r["sequence"])
                 for i, r in enumerate(designs, start=1)])

    wt_combined = args.separator.join((native_seq or wt_chain)[ch]
                                      for ch in chains)
    af2 = [("WT_5OCM", wt_combined)]
    af2 += [(r["design_name"], r["sequence"]) for r in designs]
    write_fasta(os.path.join(args.out_dir, "designs_for_af2.fasta"), af2)

    counts = {}
    for r in designs:
        for m in r["mutations_fasta"].split(";"):
            if m:
                counts[m] = counts.get(m, 0) + 1
    with open(os.path.join(args.out_dir, "mutation_counts.tsv"), "w") as fh:
        fh.write("mutation_fasta\tcount\n")
        for m, c in sorted(counts.items(), key=lambda x: -x[1]):
            fh.write(f"{m}\t{c}\n")
    print(f"[ok] written: {os.path.join(args.out_dir, 'mutation_counts.tsv')}")

    asym = [r for r in designs if not r["symmetric_chains"]]
    viol = [r for r in designs if r["violates_fixed"]]
    print("\n--- summary ---")
    print(f"unique designs                 : {len(designs)}")
    print(f"Mutationen pro Design (min/max): "
          f"{min(r['n_mutations'] for r in designs)}/"
          f"{max(r['n_mutations'] for r in designs)}")
    print(f"not symmetric between chains   : {len(asym)}")
    print(f"fixierte Position veraendert   : {len(viol)}")
    if viol:
        print("[!] these designs violate the constraints and should be "
              "discarded:")
        for r in viol[:10]:
            print(f"    id={r['id']} {r['violates_fixed']}")
        if core_labels:
            print("    (betrifft katalytisches Zentrum / first shell: "
                  + ", ".join(sorted(
                      set(v.split(":")[0] for r in viol
                          for v in r["violates_fixed"].split(";"))
                      & core_labels)) + ")")
    if asym:
        print("[!] designs that are not symmetric: check --symmetry_residues in "
              "Runskript pruefen.")
    print("\ntop 10 positions by how often they were mutated (FASTA index):")
    for m, c in sorted(counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {m}: {c}x")


if __name__ == "__main__":
    main()
