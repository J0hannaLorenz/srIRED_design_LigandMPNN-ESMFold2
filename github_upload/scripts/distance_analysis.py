#!/usr/bin/env python3
"""Step 2 - distance analysis for the active-site constraints.

Not through homologues but straight from the structure file: for every
protein residue the smallest distance from one of its heavy atoms to a heavy
atom of the cofactor (and of the substrate, when the two are told apart).

Writes:
  distances.csv   per chain and per fasta_index: smallest distance, nearest
                  atom, nearest ligand
  on screen:      the residues in shell 1 and shell 2, in the PDB numbering
                  of both chains

Two distance measures are reported separately:

  dist_<chain>    the distance within that chain
  dist_min        the minimum over all chains at the same fasta_index
                  (in a dimer one binding pocket is sometimes better
                  resolved than the other; dist_min is the more
                  conservative measure)
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import (DEFAULT_LIGANDS, parse_pdb, read_csv,  # noqa: E402
                     write_csv)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def collect_ligands(st, resnames):
    out = []
    for ch, residues in st.ligands.items():
        for r in residues:
            if r.resname in resnames:
                out.append(r)
    return out


def min_distance(res, lig):
    """Smallest heavy-atom distance between two residues."""
    a = [(at.x, at.y, at.z, at.name) for at in res.atoms if at.is_heavy]
    b = [(at.x, at.y, at.z, at.name) for at in lig.atoms if at.is_heavy]
    if not a or not b:
        return (float("inf"), "", "")
    if np is not None:
        pa = np.array([(x, y, z) for x, y, z, _ in a])
        pb = np.array([(x, y, z) for x, y, z, _ in b])
        d = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1))
        i, j = divmod(int(d.argmin()), d.shape[1])
        return (float(d[i, j]), a[i][3], b[j][3])
    best = (float("inf"), "", "")
    for ax, ay, az, an in a:
        for bx, by, bz, bn in b:
            d = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
            if d < best[0]:
                best = (d, an, bn)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--mapping", required=True, help="mapping.csv from step 1")
    ap.add_argument("--chains", default="A,F")
    ap.add_argument("--ligand-resnames", default=",".join(DEFAULT_LIGANDS),
                    help="Residue-Namen des Cofaktors (Default: NAP,NDP,NAD,NAI)")
    ap.add_argument("--ligand-substrate", default="",
                    help="residue names of the substrate (for example LIG). "
                         "Empty = off.")
    ap.add_argument("--ligand-cofactor", default="",
                    help="residue names of the cofactor. Empty = off.")
    ap.add_argument("--split-by-size", type=int, default=0, metavar="N",
                    help="instead of going by name: ligand copies with >= N heavy atoms "
                         "count as the cofactor, smaller ones as the substrate. "
                         "Vorhersagen, in denen alles 'LIG' heisst (NADP hat 48). "
                         "Structure predictors assign the ligand chains "
                         "differently, so the atom count is safer than the "
                         "chain name.")
    ap.add_argument("--shell1", type=float, default=4.5,
                    help="cutoff for the first shell in Angstrom (default 4.5)")
    ap.add_argument("--shell2", type=float, default=8.0,
                    help="cutoff for the second shell in Angstrom (default 8.0)")
    ap.add_argument("--out-dir", default="work")
    ap.add_argument("--out-name", default="distances.csv",
                    help="name of the output file inside out-dir")
    args = ap.parse_args()

    chains = [c.strip() for c in args.chains.split(",") if c.strip()]
    resnames = {r.strip().upper() for r in args.ligand_resnames.split(",") if r.strip()}
    os.makedirs(args.out_dir, exist_ok=True)

    st = parse_pdb(args.pdb)
    ligs = collect_ligands(st, resnames)
    if not ligs:
        found = sorted({r.resname for rs in st.ligands.values() for r in rs})
        raise SystemExit(
            f"no ligand named one of {sorted(resnames)} was found.\n"
            f"present in the file: {found}\n"
            f"Bitte --ligand-resnames anpassen.")
    print("Gefundene Cofaktor-Kopien:")
    for r in ligs:
        print(f"  {r.resname} {r.chain}{r.resseq} "
              f"({len([a for a in r.atoms if a.is_heavy])} Schweratome)")

    mapping = read_csv(args.mapping)
    # Nachschlagetabelle: (chain, pdbnum, icode) -> fasta_index
    idx_of = {}
    for row in mapping:
        for ch in chains:
            if row.get(f"{ch}_pdbnum"):
                idx_of[(ch, int(row[f"{ch}_pdbnum"]),
                        row.get(f"{ch}_icode", "").strip())] = int(row["fasta_index"])

    # Abstaende berechnen
    per_index = {int(r["fasta_index"]): {} for r in mapping}
    for ch in chains:
        for res in st.protein.get(ch, []):
            best = (float("inf"), "", "", None)
            for lig in ligs:
                d, an, bn = min_distance(res, lig)
                if d < best[0]:
                    best = (d, an, bn, lig)
            fi = idx_of.get((ch, res.resseq, res.icode.strip()))
            if fi is None:
                continue
            per_index[fi][ch] = {
                "dist": best[0], "atom": best[1], "lig_atom": best[2],
                "lig": f"{best[3].resname}_{best[3].chain}{best[3].resseq}"
                       if best[3] else "",
            }

    # --- optional: substrate and cofactor told apart ---
    extra = {}
    sub_ligs, cof_ligs = [], []
    if args.split_by_size:
        every_lig = [r for rs in st.ligands.values() for r in rs]
        for r in every_lig:
            n = len([a for a in r.atoms if a.is_heavy])
            (cof_ligs if n >= args.split_by_size else sub_ligs).append(r)
    else:
        if args.ligand_substrate:
            names = {x.strip().upper() for x in args.ligand_substrate.split(",") if x.strip()}
            sub_ligs = collect_ligands(st, names)
        if args.ligand_cofactor:
            names = {x.strip().upper() for x in args.ligand_cofactor.split(",") if x.strip()}
            cof_ligs = collect_ligands(st, names)
    if sub_ligs or cof_ligs:
        print()
        print(f"Substrat-Kopien : {len(sub_ligs)}"
              + (f" ({len([a for a in sub_ligs[0].atoms if a.is_heavy])} Schweratome)" if sub_ligs else ""))
        print(f"Cofaktor-Kopien : {len(cof_ligs)}"
              + (f" ({len([a for a in cof_ligs[0].atoms if a.is_heavy])} Schweratome)" if cof_ligs else ""))
        for ch in chains:
            for res in st.protein.get(ch, []):
                fi = idx_of.get((ch, res.resseq, res.icode.strip()))
                if fi is None:
                    continue
                e = extra.setdefault(fi, {})
                for lab, group in (("substrate", sub_ligs), ("cofactor", cof_ligs)):
                    if not group:
                        continue
                    best = (float("inf"), "", "", None)
                    for lig in group:
                        d, an, bn = min_distance(res, lig)
                        if d < best[0]:
                            best = (d, an, bn, lig)
                    prev = e.get(lab)
                    if prev is None or best[0] < prev["dist"]:
                        e[lab] = {"dist": best[0], "atom": best[1], "lig_atom": best[2],
                                  "lig": f"{best[3].resname or 'LIG'}_{best[3].chain}{best[3].resseq}"
                                         if best[3] else ""}

    rows = []
    for row in mapping:
        fi = int(row["fasta_index"])
        out = {"fasta_index": fi, "ref_aa": row["ref_aa"]}
        dists = []
        for ch in chains:
            info = per_index[fi].get(ch)
            out[f"{ch}_label"] = row.get(f"{ch}_label", "")
            out[f"{ch}_pdbnum"] = row.get(f"{ch}_pdbnum", "")
            if info and info["dist"] < float("inf"):
                out[f"dist_{ch}"] = round(info["dist"], 2)
                out[f"nearest_atom_{ch}"] = info["atom"]
                out[f"nearest_lig_{ch}"] = f"{info['lig']}:{info['lig_atom']}"
                dists.append(info["dist"])
            else:
                out[f"dist_{ch}"] = ""
                out[f"nearest_atom_{ch}"] = ""
                out[f"nearest_lig_{ch}"] = ""
        if dists:
            dmin = min(dists)
            out["dist_min"] = round(dmin, 2)
            out["dist_max"] = round(max(dists), 2)
            out["shell"] = ("shell1" if dmin <= args.shell1 else
                            "shell2" if dmin <= args.shell2 else "outside")
        else:
            out["dist_min"] = ""
            out["dist_max"] = ""
            out["shell"] = "not_observed"
        # extra columns, only when substrate and cofactor were told apart
        e = extra.get(fi)
        if e:
            for lab in ("substrate", "cofactor"):
                v = e.get(lab)
                if v and v["dist"] < float("inf"):
                    out[f"dist_{lab}"] = round(v["dist"], 2)
                    out[f"nearest_atom_{lab}"] = v["atom"]
                    out[f"nearest_lig_{lab}"] = f"{v['lig']}:{v['lig_atom']}"
                else:
                    out[f"dist_{lab}"] = ""
                    out[f"nearest_atom_{lab}"] = ""
                    out[f"nearest_lig_{lab}"] = ""
            beide = [out[f"dist_{l}"] for l in ("substrate", "cofactor")
                     if out.get(f"dist_{l}") != ""]
            out["dist_min_both"] = round(min(beide), 2) if beide else ""
        rows.append(out)

    fields = ["fasta_index", "ref_aa"]
    for ch in chains:
        fields += [f"{ch}_pdbnum", f"{ch}_label", f"dist_{ch}",
                   f"nearest_atom_{ch}", f"nearest_lig_{ch}"]
    fields += ["dist_min", "dist_max", "shell"]
    if extra:
        for lab in ("substrate", "cofactor"):
            fields += [f"dist_{lab}", f"nearest_atom_{lab}", f"nearest_lig_{lab}"]
        fields += ["dist_min_both"]
    write_csv(os.path.join(args.out_dir, args.out_name), fields, rows)

    for shell, cut in (("shell1", args.shell1), ("shell2", args.shell2)):
        sel = [r for r in rows if r["shell"] == shell]
        print(f"\n{shell} (<= {cut} A): {len(sel)} positions")
        print("  " + ", ".join(
            f"{r['ref_aa']}{r['fasta_index']}"
            f"[{'/'.join(str(r[f'{ch}_pdbnum']) or '-' for ch in chains)}]"
            f"={r['dist_min']}A" for r in sel))
    print("\nLesehilfe: G117[117/1117] = FASTA-Index 117, PDB-Nummer 117 in "
          f"chain {chains[0]} and 1117 in chain {chains[1]}.")

    asym = [r for r in rows if r["dist_min"] != "" and r["dist_max"] != ""
            and (r["dist_max"] - r["dist_min"]) > 1.5
            and r["dist_min"] <= args.shell2]
    if asym:
        print(f"\n[i] {len(asym)} positions within {args.shell2} A are "
              f"zwischen den Chains um mehr als 1.5 A verschieden "
              f"(unterschiedliche Konformation / Besetzung):")
        for r in asym[:15]:
            print(f"    {r['ref_aa']}{r['fasta_index']}: " + ", ".join(
                f"{ch}={r[f'dist_{ch}']}" for ch in chains))


if __name__ == "__main__":
    main()
