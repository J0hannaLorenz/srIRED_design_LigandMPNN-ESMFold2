#!/usr/bin/env python3
"""Step 3 - combine the constraints and build the LigandMPNN strings.

Collects everything that must not be mutated:

  * the catalytic centre (--catalytic)
  * the first-shell residues (--first-shell)
  * everything within a given distance of a ligand (--fix-within-dist)
  * optionally the conserved positions from the conservation analysis
  * positions resolved in only one chain, or holding different amino acids
    in the two chains (not designable symmetrically)

and writes:
  constraints.csv            overview table with the reason per position
  fixed_residues.txt         the string for --fixed_residues
  designable_residues.txt    the free positions, for checking
  symmetry_residues.txt      the groups for --symmetry_residues
  symmetry_weights.txt       the weights for --symmetry_weights

The positions in --catalytic / --first-shell are checked against the
structure: if the amino acid there does not match the one given, the script
stops and suggests the reading that would fit. That rules out fixing the
wrong residue by accident.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import parse_position_list, read_csv, write_csv  # noqa: E402


def load_mapping(path, chains):
    rows = read_csv(path)
    by_index = {int(r["fasta_index"]): r for r in rows}
    by_pdb = {ch: {} for ch in chains}
    for r in rows:
        for ch in chains:
            if r.get(f"{ch}_pdbnum"):
                key = (int(r[f"{ch}_pdbnum"]), r.get(f"{ch}_icode", "").strip())
                by_pdb[ch][key] = r
    return rows, by_index, by_pdb


def resolve_positions(tokens, label, mapping, by_index, by_pdb, chains,
                      numbering):
    """Position labels -> list of fasta_index. Validates the amino acid."""
    out, problems = [], []
    mode, _, mode_chain = numbering.partition(":")
    for aa, num, icode in tokens:
        row = None
        if mode == "fasta":
            row = by_index.get(num)
            got = row["ref_aa"] if row else None
        else:
            row = by_pdb.get(mode_chain, {}).get((num, icode))
            got = row[f"{mode_chain}_aa"] if row else None
        if row is None:
            alts = []
            for ch in chains:
                r2 = by_pdb.get(ch, {}).get((num, icode))
                if r2 and (not aa or r2.get(f"{ch}_aa") == aa):
                    alts.append(f"--numbering pdb:{ch} (dort existiert {num}"
                                f" = {r2.get(f'{ch}_aa')})")
            r3 = by_index.get(num)
            if r3 and (not aa or r3["ref_aa"] == aa):
                alts.append(f"--numbering fasta (FASTA-Index {num} = "
                            f"{r3['ref_aa']})")
            problems.append((aa, num, icode,
                             f"Position {num} gibt es in dieser Interpretation "
                             f"does not", sorted(set(alts))))
            continue
        if aa and got and aa != got:
            # Alternativen vorschlagen
            alts = []
            for ch in chains:
                r2 = by_pdb.get(ch, {}).get((num, icode))
                if r2 and r2.get(f"{ch}_aa") == aa:
                    alts.append(f"--numbering pdb:{ch} (dort ist {num} = {aa})")
            r3 = by_index.get(num)
            if r3 and r3["ref_aa"] == aa:
                alts.append(f"--numbering fasta (FASTA-Index {num} = {aa})")
            for ch in chains:
                for (pn, ic), r4 in by_pdb.get(ch, {}).items():
                    if r4.get(f"{ch}_aa") == aa and abs(pn - num) <= 2:
                        alts.append(f"{aa} liegt in Chain {ch} bei {pn}")
            problems.append((aa, num, icode,
                             f"expected {aa}, the structure holds {got}",
                             sorted(set(alts))))
            continue
        out.append(int(row["fasta_index"]))
    if problems:
        print(f"\n[ERROR] {label}: {len(problems)} position(s) do not match "
              f"the structure (reading: --numbering {numbering}):")
        for aa, num, icode, msg, alts in problems:
            print(f"  {aa}{num}{icode}: {msg}")
            for a in alts:
                print(f"      suggestion: {a}")
        raise SystemExit(
            "\nAbbruch. Bitte --numbering korrigieren (pdb:A, pdb:F oder "
            "fasta) or adjust the list of positions. That rules out fixing "
            "the wrong residue by accident.")
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--distances", default=None)
    ap.add_argument("--conservation", default=None)
    ap.add_argument("--chains", default="A,F")
    ap.add_argument("--numbering", default="pdb:A",
                    help="how to read --catalytic/--first-shell: "
                         "pdb:A, pdb:F oder fasta (Default pdb:A)")
    ap.add_argument("--catalytic", default="")
    ap.add_argument("--first-shell", default="")
    ap.add_argument("--fix-extra", default="",
                    help="further positions to fix")
    ap.add_argument("--fix-within-dist", type=float, default=None,
                    help="fix every residue with dist_min <= X A "
                         "(braucht --distances)")
    ap.add_argument("--fix-conserved", action="store_true",
                    help="fix every position with is_conserved=1 "
                         "(braucht --conservation)")
    ap.add_argument("--design-only", default="",
                    help="optional: release only these positions for design, "
                         "alles andere fixieren")
    ap.add_argument("--fix-cys", action="store_true",
                    help="fix every cysteine (keeps disulfides intact)")
    ap.add_argument("--asymmetric-policy", choices=["fix", "design"],
                    default="fix",
                    help="positions that cannot be paired cleanly between "
                         "vorliegen: fixieren (Default) oder einzeln designen")
    ap.add_argument("--out-dir", default="work")
    args = ap.parse_args()

    chains = [c.strip() for c in args.chains.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    rows, by_index, by_pdb = load_mapping(args.mapping, chains)
    dist = {int(r["fasta_index"]): r for r in read_csv(args.distances)} \
        if args.distances else {}
    cons = {int(r["fasta_index"]): r for r in read_csv(args.conservation)} \
        if args.conservation else {}

    reasons = {int(r["fasta_index"]): [] for r in rows}

    def add(indices, why):
        for i in indices:
            reasons[i].append(why)

    if args.catalytic:
        idx = resolve_positions(parse_position_list(args.catalytic),
                                "--catalytic", rows, by_index, by_pdb, chains,
                                args.numbering)
        add(idx, "catalytic")
        print(f"[ok] catalytic centre: {len(idx)} positions verified")
    if args.first_shell:
        idx = resolve_positions(parse_position_list(args.first_shell),
                                "--first-shell", rows, by_index, by_pdb, chains,
                                args.numbering)
        add(idx, "first_shell")
        print(f"[ok] first shell: {len(idx)} positions verified")
    if args.fix_extra:
        idx = resolve_positions(parse_position_list(args.fix_extra),
                                "--fix-extra", rows, by_index, by_pdb, chains,
                                args.numbering)
        add(idx, "manual")

    if args.fix_within_dist is not None:
        if not dist:
            raise SystemExit("--fix-within-dist needs --distances")
        idx = [i for i, r in dist.items()
               if r["dist_min"] not in ("", None)
               and float(r["dist_min"]) <= args.fix_within_dist]
        add(idx, f"dist<={args.fix_within_dist}")
        print(f"[ok] distance criterion: {len(idx)} positions within "
              f"{args.fix_within_dist} A")

    if args.fix_conserved:
        if not cons:
            raise SystemExit("--fix-conserved needs --conservation")
        idx = [i for i, r in cons.items() if r.get("is_conserved") == "1"]
        add(idx, "conserved")
        print(f"[ok] conservation: {len(idx)} positions conserved")

    if args.fix_cys:
        idx = [int(r["fasta_index"]) for r in rows if r["ref_aa"] == "C"]
        add(idx, "cysteine")

    # Symmetrie-Tauglichkeit
    for r in rows:
        i = int(r["fasta_index"])
        if int(r["n_chains_observed"]) < len(chains):
            reasons[i].append("not_in_all_chains" if args.asymmetric_policy
                              == "fix" else "single_chain_only")
        elif r["chains_agree"] != "1":
            reasons[i].append("chains_differ")

    design_only_idx = None
    if args.design_only:
        design_only_idx = set(resolve_positions(
            parse_position_list(args.design_only), "--design-only", rows,
            by_index, by_pdb, chains, args.numbering))

    fix_reasons = {"catalytic", "first_shell", "manual", "conserved",
                   "cysteine", "chains_differ", "not_in_all_chains"}
    fix_reasons |= {f"dist<={args.fix_within_dist}"}

    out_rows, fixed_labels, sym_groups, designable = [], [], [], []
    for r in rows:
        i = int(r["fasta_index"])
        why = reasons[i]
        observed_all = int(r["n_chains_observed"]) == len(chains)
        is_fixed = any(w in fix_reasons for w in why)
        if design_only_idx is not None and i not in design_only_idx:
            is_fixed = True
            why = why + ["not_in_design_only"]
        labels = [r[f"{ch}_label"] for ch in chains if r[f"{ch}_label"]]
        if is_fixed:
            fixed_labels.extend(labels)
        elif observed_all:
            sym_groups.append(labels)
            designable.append(r)
        else:
            designable.append(r)  # designed on its own, no symmetry group

        d = dist.get(i, {})
        c = cons.get(i, {})
        out_rows.append({
            "fasta_index": i,
            "ref_aa": r["ref_aa"],
            **{f"{ch}_pdbnum": r.get(f"{ch}_pdbnum", "") for ch in chains},
            **{f"{ch}_label": r.get(f"{ch}_label", "") for ch in chains},
            "dist_min": d.get("dist_min", ""),
            "shell": d.get("shell", ""),
            "conservation": c.get("conservation", ""),
            "freq_wt": c.get("freq_wt", ""),
            "is_conserved": c.get("is_conserved", ""),
            "status": "fixed" if is_fixed else "designable",
            "reason": "|".join(dict.fromkeys(why)) if why else "",
            "mpnn_fix_string": " ".join(labels) if is_fixed else "",
        })

    fields = ["fasta_index", "ref_aa"]
    for ch in chains:
        fields += [f"{ch}_pdbnum", f"{ch}_label"]
    fields += ["dist_min", "shell", "conservation", "freq_wt", "is_conserved",
               "status", "reason", "mpnn_fix_string"]
    write_csv(os.path.join(args.out_dir, "constraints.csv"), fields, out_rows)

    fixed_str = " ".join(fixed_labels)
    sym_str = "|".join(",".join(g) for g in sym_groups)
    wt_str = "|".join(",".join(f"{1.0 / len(g):.4f}" for _ in g)
                      for g in sym_groups)
    des_str = " ".join(lbl for r in designable for lbl in
                       [r[f"{ch}_label"] for ch in chains] if lbl)

    od = args.out_dir
    for name, text in (("fixed_residues.txt", fixed_str),
                       ("symmetry_residues.txt", sym_str),
                       ("symmetry_weights.txt", wt_str),
                       ("designable_residues.txt", des_str)):
        with open(os.path.join(od, name), "w") as fh:
            fh.write(text + "\n")
        print(f"[ok] written: {os.path.join(od, name)}")

    with open(os.path.join(od, "ligandmpnn_env.sh"), "w") as fh:
        fh.write("# written by build_constraints.py - read it in bash with:\n")
        fh.write("#   source ligandmpnn_env.sh\n")
        fh.write(f'FIXED_RESIDUES="{fixed_str}"\n')
        fh.write(f'SYMMETRY_RESIDUES="{sym_str}"\n')
        fh.write(f'SYMMETRY_WEIGHTS="{wt_str}"\n')
        fh.write("export FIXED_RESIDUES SYMMETRY_RESIDUES SYMMETRY_WEIGHTS\n")
    print(f"[ok] written: {os.path.join(od, 'ligandmpnn_env.sh')}")

    n_fixed_pos = sum(1 for r in out_rows if r["status"] == "fixed")
    print("\n--- summary ---")
    print(f"reference positions           : {len(out_rows)}")
    print(f"fixed (positions)             : {n_fixed_pos}")
    print(f"fixed (residue labels)        : {len(fixed_labels)}")
    print(f"designable (positions)        : {len(designable)}")
    print(f"symmetry groups               : {len(sym_groups)}")
    counts = {}
    for r in out_rows:
        if r["status"] == "fixed":
            for w in r["reason"].split("|"):
                if w:
                    counts[w] = counts.get(w, 0) + 1
    print("reasons for fixing            : "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    unpaired = [r for r in designable
                if any(not r[f"{ch}_label"] for ch in chains)]
    if unpaired:
        print(f"[!] {len(unpaired)} designable positions are not present in both "
              f"chains and are therefore not tied symmetrically.")
    print("\ncheck of the fixed core positions:")
    for r in out_rows:
        if any(w in ("catalytic", "first_shell") for w in r["reason"].split("|")):
            print(f"  fasta {r['fasta_index']:>4} {r['ref_aa']}  "
                  + "  ".join(f"{ch}:{r[f'{ch}_label'] or '-'}" for ch in chains)
                  + f"   dist_min={r['dist_min'] or '-'}  ({r['reason']})")


if __name__ == "__main__":
    main()
