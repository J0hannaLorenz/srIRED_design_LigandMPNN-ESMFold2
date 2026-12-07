#!/usr/bin/env python3
"""Step 3 - conservation analysis for the evolutionary constraints.

Separate from the distance analysis: all that counts here is how conserved a
position is among homologues. Two ways in, both anchored on the query (so
that the column fasta_index means the position in the reference sequence
from step 1):

  A) a BLAST table with alignment columns (needs no alignment program)
  B) a finished multiple alignment whose first sequence is the query

Writes conservation.csv with n_seqs, gap_fraction, freq_wt, entropy_bits
and the resulting is_conserved flag.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ocm_lib import (read_csv, read_fasta, shannon_entropy,  # noqa: E402
                     write_csv)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
MAXH = math.log(20, 2)

BLAST_DEFAULT_COLS = ("qseqid sseqid pident length qstart qend sstart send "
                      "evalue bitscore qseq sseq").split()


def from_blast(path, cols, query_len, min_identity, max_identity, max_evalue):
    """Collects query-anchored columns from a BLAST table."""
    need = {"sseqid", "pident", "qstart", "qseq", "sseq"}
    missing = need - set(cols)
    if missing:
        raise SystemExit(f"In --blast-cols fehlen Spalten: {sorted(missing)}")
    ci = {c: i for i, c in enumerate(cols)}
    per_subject = {}
    kept = skipped = 0
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) < len(cols):
                continue
            pid = float(f[ci["pident"]]) / 100.0
            ev = float(f[ci["evalue"]]) if "evalue" in ci else 0.0
            if pid < min_identity or pid > max_identity or ev > max_evalue:
                skipped += 1
                continue
            sid = f[ci["sseqid"]]
            qseq, sseq = f[ci["qseq"]], f[ci["sseq"]]
            qpos = int(f[ci["qstart"]])
            col = per_subject.setdefault(sid, {})
            for qc, sc in zip(qseq, sseq):
                if qc == "-":
                    continue
                if 1 <= qpos <= query_len and qpos not in col:
                    col[qpos] = sc.upper()
                qpos += 1
            kept += 1
    print(f"BLAST-HSPs: {kept} verwendet, {skipped} durch Filter verworfen, "
          f"{len(per_subject)} distinct hit sequences")
    return [{p: a for p, a in d.items()} for d in per_subject.values()]


def from_msa(path, query_len):
    recs = read_fasta(path)
    if len(recs) < 2:
        raise SystemExit("the alignment holds fewer than 2 sequences.")
    qname, qaln = recs[0]
    print(f"MSA: Query = {qname}, {len(recs) - 1} Homologe, "
          f"{len(qaln)} Alignmentspalten")
    col_to_qpos, qpos = {}, 0
    for ci, c in enumerate(qaln):
        if c not in "-.":
            qpos += 1
            col_to_qpos[ci] = qpos
    if qpos != query_len:
        print(f"[!] the query in the alignment has {qpos} residues, the "
              f"reference has {query_len}. Check that the same sequence "
              f"was used.")
    out = []
    for name, aln in recs[1:]:
        d = {}
        for ci, c in enumerate(aln):
            p = col_to_qpos.get(ci)
            if p:
                d[p] = c.upper()
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--blast-tsv")
    src.add_argument("--msa")
    ap.add_argument("--query-fasta", required=True,
                    help="work/query.fasta from step 1 (defines fasta_index)")
    ap.add_argument("--mapping", default=None,
                    help="optional mapping.csv, um PDB-Nummern mitzuschreiben")
    ap.add_argument("--chains", default="A,F")
    ap.add_argument("--blast-cols", default=" ".join(BLAST_DEFAULT_COLS),
                    help="Spalten des -outfmt 6 Strings")
    ap.add_argument("--min-identity", type=float, default=0.30)
    ap.add_argument("--max-identity", type=float, default=0.95,
                    help="nahezu identische Treffer ausschliessen (Redundanz)")
    ap.add_argument("--max-evalue", type=float, default=1e-4)
    ap.add_argument("--max-gap-fraction", type=float, default=0.5,
                    help="positions with more gaps than this count as unreliable")
    ap.add_argument("--conservation-threshold", type=float, default=0.80,
                    help="is_conserved = 1, wenn conservation >= Schwelle")
    ap.add_argument("--freq-wt-threshold", type=float, default=0.80,
                    help="alternatively: frequency of the wild-type amino acid")
    ap.add_argument("--out-dir", default="work")
    args = ap.parse_args()

    chains = [c.strip() for c in args.chains.split(",") if c.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    qrecs = read_fasta(args.query_fasta)
    if not qrecs:
        raise SystemExit(f"{args.query_fasta} holds no sequence.")
    query = qrecs[0][1].upper().replace("-", "")
    n = len(query)

    if args.blast_tsv:
        homologs = from_blast(args.blast_tsv, args.blast_cols.split(),
                              n, args.min_identity, args.max_identity,
                              args.max_evalue)
    else:
        homologs = from_msa(args.msa, n)
    if not homologs:
        raise SystemExit("no homologues left after filtering - loosen the thresholds.")

    pdbnum = {}
    if args.mapping:
        for row in read_csv(args.mapping):
            pdbnum[int(row["fasta_index"])] = row

    rows = []
    for i, wt in enumerate(query, start=1):
        counts = {}
        gaps = 0
        for d in homologs:
            c = d.get(i)
            if c is None or c in "-.":
                gaps += 1
            elif c in AA20:
                counts[c] = counts.get(c, 0) + 1
        n_seq = sum(counts.values())
        total = n_seq + gaps
        h = shannon_entropy(counts) if n_seq else 0.0
        cons = (1.0 - h / MAXH) if n_seq else 0.0
        freq_wt = (counts.get(wt, 0) / n_seq) if n_seq else 0.0
        gap_frac = (gaps / total) if total else 1.0
        consensus = max(counts, key=counts.get) if counts else ""
        # An extra number, for documentation only and NOT a criterion:
        # the frequency of the most common amino acid, same denominator as
        # freq_wt. This is what other workflows call plurality_frequency.
        plurality = (counts[consensus] / n_seq) if (counts and n_seq) else 0.0
        reliable = n_seq >= 10 and gap_frac <= args.max_gap_fraction
        is_cons = int(reliable and (cons >= args.conservation_threshold
                                    or freq_wt >= args.freq_wt_threshold))
        row = {
            "fasta_index": i, "ref_aa": wt, "n_seqs": n_seq,
            "gap_fraction": round(gap_frac, 3),
            "freq_wt": round(freq_wt, 3),
            "entropy_bits": round(h, 3),
            "conservation": round(cons, 3),
            "consensus_aa": consensus,
            "plurality_freq": round(plurality, 3),
            "reliable": int(reliable),
            "is_conserved": is_cons,
        }
        for ch in chains:
            row[f"{ch}_pdbnum"] = pdbnum.get(i, {}).get(f"{ch}_pdbnum", "")
            row[f"{ch}_label"] = pdbnum.get(i, {}).get(f"{ch}_label", "")
        rows.append(row)

    fields = ["fasta_index", "ref_aa"]
    for ch in chains:
        fields += [f"{ch}_pdbnum", f"{ch}_label"]
    fields += ["n_seqs", "gap_fraction", "freq_wt", "entropy_bits",
               "conservation", "consensus_aa", "plurality_freq", "reliable", "is_conserved"]
    write_csv(os.path.join(args.out_dir, "conservation.csv"), fields, rows)

    cons_rows = [r for r in rows if r["is_conserved"]]
    print(f"\nKonserviert (conservation >= {args.conservation_threshold} oder "
          f"freq_wt >= {args.freq_wt_threshold}): {len(cons_rows)} von {n}")
    print("  " + ", ".join(f"{r['ref_aa']}{r['fasta_index']}"
                           for r in cons_rows))
    unrel = [r for r in rows if not r["reliable"]]
    if unrel:
        print(f"\n[i] {len(unrel)} positions have too little coverage "
              f"(fewer than 10 sequences, or many gaps) - the conservation "
              f"is not reliable there.")


if __name__ == "__main__":
    main()
