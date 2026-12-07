#!/usr/bin/env python3
"""Step 6: pLDDT and Ca-RMSD per design.

Reads the folded structures and measures, for every design, the Ca-RMSD
against the folded wild type and against chain A of the design structure
(the template the sequences were designed on). Each RMSD is reported three
times: over the whole chain, over the pocket residues only, and over the
designable positions only. That separation matters - a backbone that moves
only where design was allowed is a different thing from one that moves
inside the pocket.

Writes esmfold/RESULTS.md and work/esmfold_rmsd.tsv, which step 7 reads.

Usage:  bash 06_esmfold_check.sh
"""
import argparse
import csv
import os
import sys

import numpy as np

THREE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V',
}


def read_fasta(path):
    out = []
    name = None
    buf = []
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            if name is not None:
                out.append((name, ''.join(buf)))
            name = line[1:].split()[0]
            buf = []
        elif line:
            buf.append(line)
    if name is not None:
        out.append((name, ''.join(buf)))
    return out


def ca_trace(path, chain=None):
    """Ca coordinates and pLDDT per residue number, from PDB or mmCIF.

    Without a chain given, the FIRST chain in the file is used - which is
    what both a single-chain prediction and a dimer (chain A) need.
    """
    if path.lower().endswith('.cif'):
        return _ca_trace_cif(path, chain)
    xyz = {}
    plddt = {}
    first = chain
    for line in open(path):
        if not line.startswith('ATOM'):
            continue
        if line[16] not in (' ', 'A'):
            continue
        if first is None:
            first = line[21]
        if line[21] != first:
            continue
        if line[12:16].strip() != 'CA':
            continue
        n = int(line[22:26])
        xyz[n] = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
        try:
            plddt[n] = float(line[60:66])
        except ValueError:
            pass
    return xyz, plddt


def _ca_trace_cif(path, chain=None):
    """Minimal mmCIF reader for _atom_site - ESMFold2 writes CIF."""
    cols = {}
    xyz = {}
    plddt = {}
    first = chain
    in_loop = False
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('_atom_site.'):
            cols[line.split('.', 1)[1].strip()] = len(cols)
            in_loop = True
            continue
        if not in_loop:
            continue
        if line.startswith(('#', 'loop_', '_')) or not line.strip():
            if xyz:
                break
            continue
        f = line.split()
        if len(f) < len(cols):
            continue
        get = lambda k: f[cols[k]] if k in cols else '.'
        if get('group_PDB') not in ('ATOM', '.'):
            continue
        if get('label_atom_id').strip('"') != 'CA':
            continue
        ch = get('auth_asym_id')
        if ch == '.':
            ch = get('label_asym_id')
        if first is None:
            first = ch
        if ch != first:
            continue
        num = get('auth_seq_id')
        if num == '.':
            num = get('label_seq_id')
        try:
            n = int(num)
            xyz[n] = np.array([float(get('Cartn_x')), float(get('Cartn_y')),
                               float(get('Cartn_z'))])
            b = get('B_iso_or_equiv')
            if b not in ('.', '?'):
                plddt[n] = float(b)
        except ValueError:
            continue
    return xyz, plddt


def kabsch_rmsd(P, Q):
    """RMSD after optimal superposition, plus the transformation."""
    pm, qm = P.mean(0), Q.mean(0)
    Pc, Qc = P - pm, Q - qm
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    rms = float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))
    return rms, (lambda X: (X - pm) @ R + qm)


def subset_rmsd(a, b, keys, transform=None):
    """RMSD over a subset. With transform: the pose from the full superposition."""
    keys = [k for k in keys if k in a and k in b]
    if len(keys) < 3:
        return float('nan'), 0
    P = np.array([a[k] for k in keys])
    Q = np.array([b[k] for k in keys])
    if transform is not None:
        return float(np.sqrt(((transform(P) - Q) ** 2).sum(1).mean())), len(keys)
    return kabsch_rmsd(P, Q)[0], len(keys)


def find_pdbs(pdb_dir, labels):
    """Matches the structure files in the input folder to the sequence names.

    First an exact <label>.cif or <label>.pdb, then any file whose name
    contains the label, and last - only when the count matches - the
    alphabetische Reihenfolge.
    """
    if not os.path.isdir(pdb_dir):
        raise SystemExit(f"[!] input folder missing: {pdb_dir}\n"
                         "    Fold the sequences first: bash 06g_esmfold2_gpu.sh")
    files = []
    for root, _, names in os.walk(pdb_dir):
        for n in sorted(names):
            if n.lower().endswith(('.pdb', '.cif')) and not n.startswith('.'):
                files.append(os.path.join(root, n))
    if not files:
        raise SystemExit(f"[!] no structure file in {pdb_dir}")

    paths = {}
    rest = list(files)
    for label in labels:
        exact = [f for f in rest if os.path.basename(f) in (f"{label}.pdb", f"{label}.cif")]
        if exact:
            paths[label] = exact[0]
            rest.remove(exact[0])
            continue
        teil = [f for f in rest if label.lower() in os.path.basename(f).lower()]
        if len(teil) == 1:
            paths[label] = teil[0]
            rest.remove(teil[0])

    missing = [l for l in labels if l not in paths]
    if missing:
        if len(files) == len(labels):
            print(f"[i] the names do not match {missing} - using alphabetical "
                  f"order, because there are exactly {len(labels)} files:")
            for label, f in zip(labels, files):
                paths[label] = f
        elif not paths:
            raise SystemExit(
                f"[!] not a single file could be matched. Names like "
                f"{missing[0]}.cif were expected.\n"
                f"    found: {len(files)} file(s), for example "
                f"{', '.join(os.path.basename(f) for f in files[:3])}\n"
                f"    Please name the files after the FASTA entries.")
        else:
            # A partial set is the normal case: the FASTA holds every design
            # but only some have been folded. Then what is there gets
            # evaluated and the rest is only reported - stopping would be
            # wrong here.
            print(f"[i] {len(missing)} of {len(labels)} sequences are not folded "
                  f"yet and are skipped "
                  f"(for example {', '.join(missing[:3])}).")
            print(f"    The {len(paths)} structures that are there get evaluated.")
    return paths


def fold_local(seqs, out_dir, device_pref, chunk_size):
    """Folds with transformers EsmForProteinFolding. Returns {name: path}."""
    try:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding
    except ImportError as exc:
        raise SystemExit(
            f"[!] {exc}\n"
            "    ESMFold lokal braucht transformers:\n"
            "      pip install 'transformers>=4.25' accelerate\n"
            "    and downloads the weights on first use from\n"
            "    facebook/esmfold_v1 (8,4 GB).")

    name = 'facebook/esmfold_v1'
    print(f"Modell: {name}")
    tok = AutoTokenizer.from_pretrained(name)
    model = EsmForProteinFolding.from_pretrained(name, low_cpu_mem_usage=True)
    model.eval()
    if chunk_size:
        model.trunk.set_chunk_size(chunk_size)
        print(f"chunk_size: {chunk_size} (spart Arbeitsspeicher)")
    device = 'cpu'
    if device_pref == 'mps' and torch.backends.mps.is_available():
        device = 'mps'
    model.to(device)
    print(f"device: {device}")

    paths = {}
    for label, seq in seqs:
        print(f"  folding {label} ({len(seq)} residues) ...", flush=True)
        enc = tok([seq], return_tensors='pt', add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        pdb = model.output_to_pdb(out)[0]
        p = os.path.join(out_dir, f"{label}.pdb")
        open(p, 'w').write(pdb)
        paths[label] = p
        print(f"    -> {p}")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fasta', required=True,
                    help='FASTA with one chain per entry; the wild type is recognised by "WT" in its name')
    ap.add_argument('--out-dir', default='esmfold')
    ap.add_argument('--reference', default='input/WT_5OCM_homodimer_NDP_MePy.pdb',
                    help='the design template, used as the second reference')
    ap.add_argument('--reference-chain', default='A')
    ap.add_argument('--reference-offset', type=int, default=0,
                    help='PDB number of the reference minus the sequence index (1..291 -> 0)')
    ap.add_argument('--constraints', default='work/constraints.csv')
    ap.add_argument('--distances', default='work/distances.csv')
    ap.add_argument('--pocket-shell', type=float, default=8.0,
                    help='neighbourhood around the ligands for the "pocket" subset')
    ap.add_argument('--pdb-dir', default='esmfold/structures',
                    help='folder holding the folded structures from step 7')
    ap.add_argument('--fold-local', action='store_true',
                    help='fold here instead - downloads on first use '
                         '8,4 GB Modellgewichte herunter')
    ap.add_argument('--device', default='mps', choices=['mps', 'cpu'])
    ap.add_argument('--chunk-size', type=int, default=64,
                    help='0 switches chunking off')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seqs = [(n, s.split(':')[0]) for n, s in read_fasta(args.fasta)]
    if not seqs:
        raise SystemExit(f"{args.fasta} holds no sequence.")
    print(f"{len(seqs)} sequences, lengths {sorted({len(s) for _, s in seqs})}")
    # The wild type is the reference for the WT columns. It is recognised by
    # its name; if it is absent those columns stay EMPTY - silently using
    # the first design instead would be wrong and misleading.
    wt_kandidaten = [n for n, _ in seqs if 'wt' in n.lower()]
    wt_label = wt_kandidaten[0] if wt_kandidaten else None
    if wt_label is None:
        print("[i] no wild type in the FASTA (no entry with \"WT\" in its name).")
        print("    The columns 'RMSD vs folded WT' stay empty. The comparison")
        print("    is more informative with it - set ESMFOLD2_WITH_WT=\"yes\"")
        print("    in config.sh and run 06g_esmfold2_gpu.sh again.")
    else:
        print(f"wild type as reference: {wt_label}")

    if args.fold_local:
        paths = fold_local(seqs, args.out_dir, args.device, args.chunk_size)
    else:
        paths = find_pdbs(args.pdb_dir, [n for n, _ in seqs])
        print(f"using the finished structures in {args.pdb_dir}")
        for label, p in paths.items():
            print(f"  {label:<22} <- {os.path.relpath(p, args.pdb_dir)}")

    # the subsets, taken from the workflow tables
    protected, designable = set(), set()
    if os.path.exists(args.constraints):
        for r in csv.DictReader(open(args.constraints)):
            i = int(r['fasta_index'])
            (protected if r['status'] == 'fixed' else designable).add(i)
    pocket = set()
    if os.path.exists(args.distances):
        for r in csv.DictReader(open(args.distances)):
            v = r.get('dist_min_beide') or r.get('dist_min') or ''
            if v and float(v) <= args.pocket_shell:
                pocket.add(int(r['fasta_index']))

    # Referenzen
    ref_xyz, _ = ca_trace(args.reference, args.reference_chain)
    ref = {n - args.reference_offset: v for n, v in ref_xyz.items()}
    wt_xyz = ca_trace(paths[wt_label])[0] if wt_label and wt_label in paths else {}

    rows = []
    for label, seq in seqs:
        # Only what is actually folded. In a partial set labels are missing,
        # and reading paths[label] directly used to fail with a KeyError.
        if label not in paths:
            continue
        xyz, plddt = ca_trace(paths[label])
        mean_plddt = float(np.mean(list(plddt.values()))) if plddt else float('nan')
        row = {'name': label, 'n_res': len(xyz),
               'mean_plddt': round(mean_plddt, 2) if plddt else ''}

        for tag, other in (('wt_esm', wt_xyz), ('designstruktur', ref)):
            if not other:                      # no folded wild type
                row['rmsd_wt_esm'] = row['rmsd_wt_esm_pocket'] = ''
                row['rmsd_wt_esm_designable'] = ''
                continue
            keys = sorted(set(xyz) & set(other))
            if label == wt_label and tag == 'wt_esm':
                row['rmsd_wt_esm'] = 0.0
                row['rmsd_wt_esm_pocket'] = 0.0
                row['rmsd_wt_esm_designable'] = 0.0
                continue
            P = np.array([xyz[k] for k in keys])
            Q = np.array([other[k] for k in keys])
            rms, T = kabsch_rmsd(P, Q)
            row[f'rmsd_{tag}'] = round(rms, 3)
            row[f'rmsd_{tag}_pocket'] = round(subset_rmsd(xyz, other, pocket, T)[0], 3)
            row[f'rmsd_{tag}_designable'] = round(subset_rmsd(xyz, other, designable, T)[0], 3)
        rows.append(row)

    fields = ['name', 'n_res', 'mean_plddt',
              'rmsd_wt_esm', 'rmsd_wt_esm_pocket', 'rmsd_wt_esm_designable',
              'rmsd_template', 'rmsd_template_pocket',
              'rmsd_template_designable']
    tsv = os.path.join('work', 'esmfold_rmsd.tsv')
    os.makedirs('work', exist_ok=True)
    with open(tsv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f"\n[ok] written: {tsv}")

    md = [
        '# Structure check of the designs',
        '',
        f'protected positions: {len(protected)} | designable: {len(designable)} | '
        f'pocket ({args.pocket_shell:.0f} A around the ligands): {len(pocket)}',
        '',
        '| structure | residues | mean pLDDT | RMSD vs folded WT | pocket | designable | RMSD vs template | pocket | designable |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        md.append('| {name} | {n_res} | {mean_plddt} | {rmsd_wt_esm} | {rmsd_wt_esm_pocket} | '
                  '{rmsd_wt_esm_designable} | {rmsd_template} | '
                  '{rmsd_template_pocket} | {rmsd_template_designable} |'
                  .format(**{k: r.get(k, '') for k in fields}))
    md += [
        '',
        'Alle RMSD-Werte in Angstroem, Ca-Atome, nach optimaler Ueberlagerung',
        'over the whole chain; the subsets keep that pose, so that it is visible',
        'shows **where** a deviation sits.',
        '',
        '**What this check does not cover:** the RMSD is measured on a single',
        'chain and over Ca atoms only. The ligands and the dimer interface are',
        'judged by the hydride distance, the N10 distance and the substrate',
        'columns in step 7 instead - see esmfold/SELECTION.md.',
        '`af3_jobs/` zustaendig.',
    ]
    out_md = os.path.join(args.out_dir, 'RESULTS.md')
    open(out_md, 'w').write('\n'.join(md) + '\n')
    print(f"[ok] written: {out_md}")
    for line in md[4:4 + len(rows) + 2]:
        print(line)


if __name__ == '__main__':
    main()
