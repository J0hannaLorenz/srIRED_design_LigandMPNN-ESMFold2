#!/usr/bin/env python3
"""Step 1 - mapping between PDB numbering, FASTA index and the two chains.

Why this is needed: 5OCM is a dimer. The same amino acid has different
residue numbers in chain A and chain B in the PDB file, and both differ from
the index in the FASTA sequence (tags, missing residues, offsets). Every
later step - distances, conservation, fixed positions, symmetry - therefore
works through one shared column: fasta_index.

The reference sequence is taken, in this order, from:
  1. --reference-fasta, if given
  2. the SEQRES record of the first chain in the PDB file
  3. the observed (ATOM) sequence of the first chain
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import (nw_align, parse_pdb, read_fasta, write_csv,  # noqa: E402
                     write_fasta, DEFAULT_LIGANDS)


def build_mapping(st, chains, reference, ref_name):
    """Returns a list of dicts, one row per reference position."""
    per_chain = {}
    for ch in chains:
        obs = st.protein.get(ch)
        if not obs:
            raise SystemExit(f"chain '{ch}' holds no protein residues. "
                             f"Vorhandene Chains: {sorted(st.protein)}")
        obs_seq = "".join(r.one_letter for r in obs)
        pairs = nw_align(reference, obs_seq)
        ref_to_res = {}
        unmapped = []
        for ri, oi in pairs:
            if ri is not None and oi is not None:
                ref_to_res[ri] = obs[oi]
            elif oi is not None:
                unmapped.append(obs[oi])
        per_chain[ch] = {"res": obs, "map": ref_to_res, "unmapped": unmapped,
                         "seq": obs_seq}

    rows = []
    for ri, ref_aa in enumerate(reference):
        row = {"fasta_index": ri + 1, "ref_aa": ref_aa}
        n_obs = 0
        for ch in chains:
            r = per_chain[ch]["map"].get(ri)
            if r is None:
                row[f"{ch}_pdbnum"] = ""
                row[f"{ch}_icode"] = ""
                row[f"{ch}_aa"] = ""
                row[f"{ch}_label"] = ""
            else:
                row[f"{ch}_pdbnum"] = r.resseq
                row[f"{ch}_icode"] = r.icode.strip()
                row[f"{ch}_aa"] = r.one_letter
                row[f"{ch}_label"] = r.label
                n_obs += 1
        row["n_chains_observed"] = n_obs
        aas = {row[f"{ch}_aa"] for ch in chains if row[f"{ch}_aa"]}
        row["chains_agree"] = int(len(aas) <= 1)
        row["ref_matches"] = int(all(row[f"{ch}_aa"] in ("", ref_aa)
                                     for ch in chains))
        rows.append(row)
    return rows, per_chain


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", required=True, help="path to the PDB file")
    ap.add_argument("--chains", default="A,F", help="Chains des Dimers (Default: A,F)")
    ap.add_argument("--reference-fasta", default=None,
                    help="optional FASTA file that defines the FASTA index")
    ap.add_argument("--out-dir", default="work", help="Ausgabeordner")
    args = ap.parse_args()

    chains = [c.strip() for c in args.chains.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    st = parse_pdb(args.pdb)
    print(f"PDB: {args.pdb}")
    print(f"  Protein-Chains : {sorted(st.protein)}")
    print(f"  Ligand-Chains  : {sorted(st.ligands)}")
    hets = {}
    for ch, residues in st.ligands.items():
        for r in residues:
            hets.setdefault(r.resname, []).append(f"{ch}{r.resseq}")
    if hets:
        print("  HETATM residues:")
        for name in sorted(hets):
            flag = "  <-- Cofaktor-Kandidat" if name in DEFAULT_LIGANDS else ""
            print(f"     {name:>4}: {', '.join(hets[name])}{flag}")
    if not any(n in hets for n in DEFAULT_LIGANDS):
        print("  [!] no NAP/NDP/NAD/NAI found. Check the list above and pass "
              "the right name later with "
              "--ligand-resnames an.")

    # Referenzsequenz bestimmen
    if args.reference_fasta:
        recs = read_fasta(args.reference_fasta)
        if not recs:
            raise SystemExit(f"{args.reference_fasta} holds no sequence.")
        ref_name, reference = recs[0]
        reference = reference.upper().replace("-", "")
        src = f"--reference-fasta ({ref_name})"
    elif st.seqres.get(chains[0]):
        reference = st.seqres[chains[0]]
        ref_name = f"5OCM_SEQRES_{chains[0]}"
        src = f"SEQRES Chain {chains[0]}"
    else:
        reference = st.chain_sequence(chains[0])
        ref_name = f"5OCM_ATOM_{chains[0]}"
        src = f"ATOM sequence of chain {chains[0]}"
    print(f"\nReferenzsequenz (FASTA-Index 1..{len(reference)}): {src}")

    rows, per_chain = build_mapping(st, chains, reference, ref_name)

    # Report
    print("\nobserved residues per chain:")
    for ch in chains:
        res = per_chain[ch]["res"]
        mapped = len(per_chain[ch]["map"])
        print(f"  chain {ch}: {len(res)} residues, PDB numbers "
              f"{res[0].resseq}..{res[-1].resseq}, {mapped} mapped onto the reference "
              f"gemappt")
        if per_chain[ch]["unmapped"]:
            lab = ", ".join(r.label for r in per_chain[ch]["unmapped"][:12])
            print(f"     not present in the reference: {lab}"
                  f"{' ...' if len(per_chain[ch]['unmapped']) > 12 else ''}")

    both = [r for r in rows if r["n_chains_observed"] == len(chains)]
    print(f"\nPositionen in allen {len(chains)} Chains vorhanden: {len(both)}")

    # Offset-Uebersicht: fasta_index -> pdbnum je Chain
    print("\nOffsets (fasta_index -> PDB-Nummer), zusammenhaengende Bloecke:")
    for ch in chains:
        blocks = []
        prev_off = prev_idx = None
        for r in rows:
            if not r[f"{ch}_pdbnum"]:
                continue
            off = int(r[f"{ch}_pdbnum"]) - r["fasta_index"]
            if off != prev_off or (prev_idx is not None
                                   and r["fasta_index"] != prev_idx + 1):
                blocks.append([r["fasta_index"], r["fasta_index"], off])
            else:
                blocks[-1][1] = r["fasta_index"]
            prev_off, prev_idx = off, r["fasta_index"]
        txt = "; ".join(f"fasta {a}-{b}: +{o}" if o >= 0 else f"fasta {a}-{b}: {o}"
                        for a, b, o in blocks)
        print(f"  Chain {ch}: {txt}")

    mism_ref = [r for r in rows if not r["ref_matches"]]
    mism_ch = [r for r in rows if not r["chains_agree"]]
    if mism_ref:
        print(f"\n[!] {len(mism_ref)} positions where a chain does not match the "
              f"Referenz passt (erste 10):")
        for r in mism_ref[:10]:
            print(f"    fasta {r['fasta_index']} ({r['ref_aa']}): "
                  + ", ".join(f"{ch}={r[f'{ch}_aa'] or '-'}"
                              f"@{r[f'{ch}_pdbnum'] or '-'}" for ch in chains))
    if mism_ch:
        print(f"\n[!] {len(mism_ch)} positions where the two chains hold "
              f"different amino acids - those positions are "
              f"are NOT designed symmetrically later on:")
        for r in mism_ch[:10]:
            print(f"    fasta {r['fasta_index']}: "
                  + ", ".join(f"{ch}={r[f'{ch}_aa'] or '-'}" for ch in chains))
    if not mism_ref and not mism_ch:
        print("\n[ok] every observed residue matches the reference and "
              "zwischen den Chains ueberein.")

    fields = ["fasta_index", "ref_aa"]
    for ch in chains:
        fields += [f"{ch}_pdbnum", f"{ch}_icode", f"{ch}_aa", f"{ch}_label"]
    fields += ["n_chains_observed", "chains_agree", "ref_matches"]
    write_csv(os.path.join(args.out_dir, "mapping.csv"), fields, rows)

    recs = [(f"{ref_name}|reference", reference)]
    for ch in chains:
        recs.append((f"5OCM_chain{ch}|observed|"
                     f"{per_chain[ch]['res'][0].resseq}-"
                     f"{per_chain[ch]['res'][-1].resseq}",
                     per_chain[ch]["seq"]))
    write_fasta(os.path.join(args.out_dir, "sequences.fasta"), recs)
    write_fasta(os.path.join(args.out_dir, "query.fasta"),
                [(f"{ref_name}|query_for_blast", reference)])


if __name__ == "__main__":
    main()
