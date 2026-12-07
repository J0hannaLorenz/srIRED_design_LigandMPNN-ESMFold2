#!/usr/bin/env python3
"""Step 8: build one averaged structure per design out of N replicates.

Why this step exists. ESMFold2 is stochastic: its diffusion head draws random
noise, so folding the same sequence twice with two different seeds gives two
slightly different structures. With --folds N the folding step produces N
replicates per design, each with its own seed. This script condenses them
into one structure and records how much the replicates disagreed.

How it works, per design:

  1. Bring every replicate into one common frame (Kabsch over the Ca atoms of
     the first protein chain plus all ligand heavy atoms). The frame is found
     iteratively: superpose onto the current average, recompute the average,
     repeat. After a few rounds the result no longer depends on which
     replicate was used to start.
  2. Cluster the replicates by single linkage at --cutoff Angstrom, so that
     replicates agreeing within the cutoff land in one cluster. Any number of
     clusters is fine, not just two.
  3. Weight every cluster by its size divided by N. Seventy replicates out of
     a hundred in one cluster is a weight of 0.70.
  4. Average the coordinates: first within each cluster, then the cluster
     averages with their weights - 0.70 x cluster 1 + 0.30 x cluster 2 and so
     on. That averaged structure is written as <design>.cif and is what
     steps 06 and 07 measure.

Averaging coordinates has a price, and this script measures it instead of
leaving it to interpretation. The average of two orientations of one bond is
shorter than the bond, so the averaged structure can come out slightly
squashed. Three columns report that:

  bond_c11_n10        the substrate imine bond in the averaged structure.
                      In a single prediction it is about 1.31 A.
  ca_ca_max_dev       largest deviation of neighbouring Ca-Ca distances from
                      3.80 A. Small means the backbone survived averaging.
  mean_vs_rep_max     how far the average sits from the most distant
                      replicate. If this is large the replicates disagreed
                      too much for an average to mean anything - which
                      n_clusters shows as well.

Each of the first two is reported for a genuine replicate as well
(bond_c11_n10_replicate, ca_ca_max_dev_replicate), because a single
prediction does not have ideal geometry either. Only the difference,
strain_from_averaging, says what the averaging itself did. Measured on
real structures: averaging five identical copies changes nothing, while
replicates that differ by about 0.7 A strain the backbone by roughly
0.5 A. So averaging inside one cluster is harmless; averaging across two
genuinely different clusters is where the structure stops being physical,
and that is what these columns make visible.

Because pLDDT is not defined for a structure that was never predicted, the
table carries the weighted mean of the replicates' pLDDT, named
plddt_weighted_mean. The same is done for the catalytic distances, so the
table holds both numbers side by side: the distance measured ON the averaged
structure, and the weighted mean OF the distances over the replicates. They
are not the same thing.

The nearest genuine replicate is kept as <design>__nearest.cif with its own
columns, so both can be looked at. No replicate is ever deleted.

Usage:  bash 06c_consensus.sh
"""
import argparse
import collections
import sys
import csv
import glob
import os
import re
import shutil
import statistics

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from density_pick import density_pick  # noqa: E402

REP_RE = re.compile(r'^(?P<name>.+)__rep(?P<rep>\d+)$')
CA_CA_IDEAL = 3.80      # Angstrom, neighbouring Ca atoms in a protein chain


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def read_all_atoms(path):
    """Every atom of an mmCIF, in file order.

    Returns (keys, coords, lines, colspec) where keys identifies each atom so
    that two files can be checked for the same atom order, coords are the
    xyz values, and lines/colspec let the file be written back out with new
    coordinates.
    """
    keys, coords, lines = [], [], []
    cols, in_loop = {}, False
    raw = open(path).read().splitlines(keepends=True)

    # A PDB file has fixed columns instead of an _atom_site loop. The
    # wild-type reference is a .pdb, so both have to be read here.
    if not path.lower().endswith('.cif'):
        for i, line in enumerate(raw):
            if line[:6] not in ('ATOM  ', 'HETATM'):
                continue
            el = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if el == 'H':
                continue
            keys.append((line[:6].strip(), line[17:20].strip(), line[21],
                         line[22:26].strip(), line[12:16].strip()))
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            lines.append(i)
        # column offsets of x/y/z, so the writer can put them back
        return keys, np.array(coords, dtype=float), raw, lines, 'pdb'

    for i, line in enumerate(raw):
        if line.startswith('_atom_site.'):
            cols[line.split('.', 1)[1].strip()] = len(cols)
            in_loop = True
            continue
        if not in_loop or line.startswith(('#', 'loop_', '_')) or not line.strip():
            continue
        f = line.split()
        if len(f) < len(cols):
            continue
        g = lambda k: f[cols[k]] if k in cols else '.'
        ch = g('auth_asym_id') if g('auth_asym_id') != '.' else g('label_asym_id')
        keys.append((g('group_PDB'), g('label_comp_id'), ch,
                     g('auth_seq_id'), g('label_atom_id').strip('"')))
        coords.append((float(g('Cartn_x')), float(g('Cartn_y')), float(g('Cartn_z'))))
        lines.append(i)
    return keys, np.array(coords, dtype=float), raw, lines, cols


def fit_subset(keys):
    """Indices of the atoms the superposition uses: Ca of the first protein
    chain plus every ligand heavy atom."""
    prot_chains = sorted({k[2] for k in keys if k[0] == 'ATOM'})
    first = prot_chains[0] if prot_chains else None
    idx = [i for i, k in enumerate(keys)
           if (k[0] == 'ATOM' and k[2] == first and k[4] == 'CA')
           or (k[0] == 'HETATM' and not k[4].startswith('H'))]
    return idx


def write_cif_with_coords(raw, lines, cols, coords, out_path):
    """Writes the structure back out with new coordinates, format kept."""
    out = list(raw)
    if cols == 'pdb':
        for n, i in enumerate(lines):
            l = out[i].rstrip('\n')
            l = l.ljust(80)
            out[i] = (l[:30] + f"{coords[n][0]:8.3f}{coords[n][1]:8.3f}"
                      f"{coords[n][2]:8.3f}" + l[54:]).rstrip() + '\n'
        with open(out_path, 'w') as fh:
            fh.writelines(out)
        return
    for n, i in enumerate(lines):
        f = out[i].split()
        for name, val in (('Cartn_x', coords[n][0]), ('Cartn_y', coords[n][1]),
                          ('Cartn_z', coords[n][2])):
            f[cols[name]] = f"{val:.3f}"
        out[i] = ' '.join(f) + '\n'
    with open(out_path, 'w') as fh:
        fh.writelines(out)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def kabsch(P, Q):
    """Superposes P onto Q. Returns (rmsd, rotation, centroid P, centroid Q)."""
    pm, qm = P.mean(0), Q.mean(0)
    Pc, Qc = P - pm, Q - qm
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean())), R, pm, qm


def apply_fit(coords, R, pm, qm):
    return (coords - pm) @ R + qm


def common_frame(stack, idx, rounds=4):
    """Brings every replicate into one frame, independent of the starting one.

    Superposes all onto the current average over `idx`, recomputes the
    average, repeats. Converges after very few rounds.
    """
    aligned = [c.copy() for c in stack]
    ref = aligned[0][idx]
    for _ in range(rounds):
        moved = []
        for c in aligned:
            _, R, pm, qm = kabsch(c[idx], ref)
            moved.append(apply_fit(c, R, pm, qm))
        aligned = moved
        ref = np.mean([c[idx] for c in aligned], axis=0)
    return aligned


def single_linkage(dist, cutoff):
    """Clusters indices by single linkage: linked when dist <= cutoff."""
    n = len(dist)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if dist[i][j] <= cutoff:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=len, reverse=True)


def catalytic(keys, coords, d172_num=170):
    """Hydride distance C4N->C11 and N10->D172, averaged over the pockets."""
    het = collections.defaultdict(dict)
    od = collections.defaultdict(list)
    for k, xyz in zip(keys, coords):
        if k[0] == 'HETATM':
            het[(k[1], k[2])][k[4]] = np.array(xyz)
        elif k[4] in ('OD1', 'OD2'):
            try:
                if int(k[3]) == d172_num:
                    od[k[2]].append(np.array(xyz))
            except ValueError:
                pass
    cof = [d for d in het.values() if len(d) >= 40 and 'C4N' in d]
    sub = [d for d in het.values() if 0 < len(d) < 40]
    every_od = [x for v in od.values() for x in v]
    hyd, nd = [], []
    for sd in sub:
        c11 = sd.get('C11', sd.get('C1'))
        n10 = sd.get('N10')
        if c11 is not None and cof:
            hyd.append(min(float(np.linalg.norm(c11 - cd['C4N'])) for cd in cof))
        if n10 is not None and every_od:
            nd.append(min(float(np.linalg.norm(n10 - x)) for x in every_od))
    return (float(np.mean(hyd)) if hyd else float('nan'),
            float(np.mean(nd)) if nd else float('nan'))


def geometry_checks(keys, coords):
    """Did averaging damage the structure? Returns (C11=N10 bond, max Ca-Ca deviation)."""
    bond = float('nan')
    sub = collections.defaultdict(dict)
    for k, xyz in zip(keys, coords):
        if k[0] == 'HETATM':
            sub[(k[1], k[2])][k[4]] = np.array(xyz)
    lens = [float(np.linalg.norm(d['C11'] - d['N10']))
            for d in sub.values() if 'C11' in d and 'N10' in d]
    if lens:
        bond = float(np.mean(lens))

    worst = 0.0
    per_chain = collections.defaultdict(list)
    for k, xyz in zip(keys, coords):
        if k[0] == 'ATOM' and k[4] == 'CA':
            try:
                per_chain[k[2]].append((int(k[3]), np.array(xyz)))
            except ValueError:
                pass
    for ch, lst in per_chain.items():
        lst.sort()
        for (n1, a), (n2, b) in zip(lst, lst[1:]):
            if n2 == n1 + 1:
                worst = max(worst, abs(float(np.linalg.norm(a - b)) - CA_CA_IDEAL))
    return bond, worst


def rmsd_to_reference(keys, coords, ref_keys, ref_coords):
    """Ca-RMSD of the first protein chain against a reference structure."""
    def ca_map(ks, cs):
        chains = sorted({k[2] for k in ks if k[0] == 'ATOM'})
        if not chains:
            return {}
        first = chains[0]
        out = {}
        for k, xyz in zip(ks, cs):
            if k[0] == 'ATOM' and k[2] == first and k[4] == 'CA':
                try:
                    out[int(k[3])] = np.array(xyz)
                except ValueError:
                    pass
        return out
    a_, b_ = ca_map(keys, coords), ca_map(ref_keys, ref_coords)
    shared = sorted(set(a_) & set(b_))
    if len(shared) < 50:
        return float('nan')
    P = np.array([a_[i] for i in shared])
    Q = np.array([b_[i] for i in shared])
    return kabsch(P, Q)[0]


def pick_typical(values):
    """The replicate sitting where the distribution of the values is densest.

    `values` is one row per replicate, one column per measure. Each column is
    put on the same scale by its own median and spread, so no measure
    dominates just because its numbers are larger. Then the replicate closest
    to the vector of medians wins.

    Why the median and not the mean: the median is where the bulk of the
    distribution lies, and a handful of outlying replicates cannot drag it.
    That is what "the value that occurs most often" means for a continuous
    measure. The winner is always a real replicate, never a constructed one.
    """
    V = np.array(values, dtype=float)
    ok = ~np.isnan(V).any(axis=1)
    if ok.sum() == 0:
        return 0, {}, []
    med = np.median(V[ok], axis=0)
    # spread: median absolute deviation, with a floor so a constant column
    # cannot divide by zero
    mad = np.median(np.abs(V[ok] - med), axis=0)
    scale = np.where(mad > 1e-9, mad * 1.4826, 1.0)
    z = (V - med) / scale
    dist = np.sqrt(np.nansum(z ** 2, axis=1))
    dist[~ok] = np.inf
    best = int(np.argmin(dist))
    return best, {'median': med, 'scale': scale}, dist


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep-dir', default='esmfold/replicates',
                    help='folder holding <design>__repNNN.cif')
    ap.add_argument('--out-dir', default='esmfold/structures',
                    help='the structure used per design is written here')
    ap.add_argument('--cutoff', type=float, default=0.75,
                    help='clustering threshold in Angstrom (CONSENSUS_CUTOFF)')
    ap.add_argument('--weight-by', choices=['population', 'plddt', 'both'],
                    default='population',
                    help='how the replicates are weighted in the average. '
                         'population (default) = by how many replicates agree; '
                         'plddt = by the confidence of each replicate; '
                         'both = the two combined. None of these PICKS the '
                         'best replicate - see the note in the source on why '
                         'selecting by quality would reward unreliability.')
    ap.add_argument('--confidence', default='',
                    help='confidence.json of the replicates; default: '
                         '<rep-dir>/confidence.json')
    ap.add_argument('--representative',
                    choices=['typical', 'mean', 'nearest'], default='typical',
                    help='typical (the default) picks the replicate that sits '
                         'where the distribution of pLDDT and RMSD is densest. '
                         'mean builds the weighted average of the coordinates; '
                         'nearest takes the replicate closest to that average.')
    ap.add_argument('--pick-on', choices=['plddt_rmsd', 'all'],
                    default='plddt_rmsd',
                    help='which measures decide the pick: pLDDT and RMSD only '
                         '(the default), or those plus the two catalytic '
                         'distances. The distances are reported either way.')
    ap.add_argument('--wt-reference', default='',
                    help='the folded wild type, for the per-replicate RMSD that '
                         'the typical-value selection uses')
    ap.add_argument('--strain-warn', type=float, default=0.15,
                    help='warn when the averaged structure deviates from the '
                         'ideal Ca-Ca distance by more than this (A)')
    ap.add_argument('--out-tsv', default='work/consensus.tsv')
    args = ap.parse_args()

    conf_path = args.confidence or os.path.join(args.rep_dir, 'confidence.json')
    conf = {}
    if os.path.exists(conf_path):
        import json
        try:
            conf = json.load(open(conf_path))
        except Exception:
            conf = {}

    # the folded wild type, for the per-replicate RMSD
    wt_keys = wt_coords = None
    if args.wt_reference and os.path.exists(args.wt_reference):
        wt_keys, wt_coords, *_ = read_all_atoms(args.wt_reference)
        print(f"wild-type reference: {os.path.basename(args.wt_reference)}")
    elif args.representative == 'typical':
        print("[i] no --wt-reference given: the typical-value selection will use "
              "pLDDT and the catalytic distances only, without the RMSD.")

    groups = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.rep_dir, '*.cif'))
                + glob.glob(os.path.join(args.rep_dir, '*.pdb'))):
        m = REP_RE.match(os.path.splitext(os.path.basename(f))[0])
        if m:
            groups[m.group('name')].append((int(m.group('rep')), f))
    if not groups:
        raise SystemExit(
            f"[!] no replicates in {args.rep_dir}.\n"
            "    Replicates are named <design>__rep001.cif and come from the\n"
            "    folding step with more than one fold per sequence.")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_tsv) or '.', exist_ok=True)
    print(f"{len(groups)} designs, {sum(len(v) for v in groups.values())} replicates, "
          f"cutoff {args.cutoff} A, representative: {args.representative}\n")

    rows, warned = [], 0
    for name in sorted(groups):
        reps = sorted(groups[name])
        n = len(reps)
        loaded = []
        for rep, f in reps:
            keys, coords, raw, lines, cols = read_all_atoms(f)
            loaded.append((rep, f, keys, coords, raw, lines, cols))
        ref_keys = loaded[0][2]
        usable = [x for x in loaded if x[2] == ref_keys and len(x[3])]

        if len(usable) < 2:
            rep, f = reps[0]
            shutil.copyfile(f, os.path.join(args.out_dir, f"{name}.cif"))
            rows.append({'name': name, 'folds': n, 'folds_compared': len(usable),
                         'n_clusters': 1 if usable else '', 'cluster_weights': '',
                         'largest_cluster_fraction': 1.0 if usable else '',
                         'representative': os.path.basename(f),
                         'chosen_replicate': os.path.basename(f),
                         'chosen_by': 'only one replicate',
                         'plddt_chosen': '', 'rmsd_chosen': '',
                         'plddt_median': '', 'rmsd_median': '', 'rmsd_sd': '',
                         'cluster_share': '', 'n_modes': '',
                         'second_mode_at': '', 'density_bandwidth': '',
                         'nearest_replicate': os.path.basename(f),
                         'hydride_on_mean': '', 'n10_on_mean': '',
                         'hydride_weighted_mean': '', 'n10_weighted_mean': '',
                         'plddt_weighted_mean': '', 'hydride_sd': '', 'plddt_sd': '',
                         'bond_c11_n10': '', 'ca_ca_max_dev': '', 'mean_vs_rep_max': ''})
            print(f"{name:<24} only {len(usable)} of {n} replicates share the "
                  f"same atom set - nothing to average, using "
                  f"{os.path.basename(f)} unchanged.")
            if n > 1:
                print(f"{'':24} (replicates of ONE sequence always match; "
                      f"differing atom sets mean these are different sequences)")
            continue

        idx = fit_subset(ref_keys)
        aligned = common_frame([x[3] for x in usable], idx)

        m = len(aligned)
        dist = [[0.0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                d = float(np.sqrt(((aligned[i][idx] - aligned[j][idx]) ** 2).sum(1).mean()))
                dist[i][j] = dist[j][i] = d
        clusters = single_linkage(dist, args.cutoff)

        # Per-replicate confidence, needed by --weight-by.
        rep_plddt = {}
        for k in range(m):
            rep_nr = usable[k][0]
            c = conf.get(f"{name}__rep{rep_nr:03d}", {})
            if 'plddt' in c:
                try:
                    rep_plddt[k] = max(float(c['plddt']), 1e-6)
                except (TypeError, ValueError):
                    pass

        # Weighted average: inside each cluster first, then over the clusters.
        #
        # --weight-by population (the default) weights a cluster by how many
        # replicates it holds - a frequency estimate, answering "what did this
        # sequence fold into most often".
        #
        # --weight-by plddt weights each REPLICATE by its own confidence, so a
        # fold the model was sure about pulls the average harder. Note this is
        # still an average over ALL replicates; it does not pick the best one.
        # Picking the best of N would take the luckiest noise draw, which
        # flatters every design and flatters most those that scatter widely -
        # it would reward unreliability. That is why no mode here selects by
        # quality.
        use_plddt = args.weight_by in ('plddt', 'both') and len(rep_plddt) == m
        if args.weight_by in ('plddt', 'both') and not use_plddt:
            print(f"  [i] {name}: pLDDT missing for some replicate - using "
                  f"population weighting for this design")

        mean_coords = np.zeros_like(aligned[0])
        weights = []
        for cl in clusters:
            if use_plddt:
                q = [rep_plddt[i] for i in cl]
                inner = np.average([aligned[i] for i in cl], axis=0, weights=q)
                w = sum(q) if args.weight_by == 'plddt' else sum(q) * len(cl) / m
            else:
                inner = np.mean([aligned[i] for i in cl], axis=0)
                w = len(cl) / m
            weights.append(w)
            mean_coords += w * inner
        total = sum(weights) or 1.0
        if use_plddt:
            mean_coords = mean_coords / total
            weights = [w / total for w in weights]

        # the genuine replicate closest to that average
        nearest = min(range(m), key=lambda i: float(np.sqrt(
            ((aligned[i][idx] - mean_coords[idx]) ** 2).sum(1).mean())))

        # --- the measured values per replicate, for the typical-value pick ---
        per_rep_vals, per_rep_rmsd, per_rep_plddt = [], [], []
        for i, (rep, _, _, _, _, _, _) in enumerate(usable):
            h_i, n_i = catalytic(ref_keys, aligned[i])
            r_i = (rmsd_to_reference(ref_keys, aligned[i], wt_keys, wt_coords)
                   if wt_keys is not None else float('nan'))
            c = conf.get(f"{name}__rep{rep:03d}", {})
            p_i = float(c['plddt']) if 'plddt' in c else float('nan')
            per_rep_rmsd.append(r_i)
            per_rep_plddt.append(p_i)
            per_rep_vals.append([p_i, r_i, h_i, n_i])
        # The pick uses pLDDT and the Ca-RMSD only (columns 0 and 1). The
        # catalytic distances are measured and reported, but they do not
        # choose the structure - the substrate columns in the final table are
        # what tells those designs apart.
        pick_cols = [0, 1] if args.pick_on == 'plddt_rmsd' else [0, 1, 2, 3]
        cols_used = [j for j in pick_cols
                     if not all(np.isnan(v[j]) for v in per_rep_vals)]
        dens = density_pick([[v[j] for j in cols_used] for v in per_rep_vals])
        typical = dens['index'] if dens['index'] is not None else 0
        dists = []
        mean_vs_rep = max(float(np.sqrt(((aligned[i][idx] - mean_coords[idx]) ** 2).sum(1).mean()))
                          for i in range(m))

        # write both
        _, _, _, _, raw, lines, cols = usable[nearest]
        mean_path = os.path.join(args.out_dir, f"{name}.cif")
        near_path = os.path.join(args.out_dir, f"{name}__nearest.cif")
        chosen_idx = {'typical': typical, 'nearest': nearest}.get(
            args.representative, nearest)
        if args.representative == 'mean':
            write_cif_with_coords(raw, lines, cols, mean_coords, mean_path)
            write_cif_with_coords(raw, lines, cols, aligned[nearest], near_path)
        else:
            # a real replicate is the design's structure
            _, _, _, _, raw_c, lines_c, cols_c = usable[chosen_idx]
            write_cif_with_coords(raw_c, lines_c, cols_c, aligned[chosen_idx], mean_path)
            write_cif_with_coords(raw, lines, cols, mean_coords,
                                  os.path.join(args.out_dir, f"{name}__mean.cif"))

        # numbers on the averaged structure
        h_mean, n_mean = catalytic(ref_keys, mean_coords)
        bond, ca_dev = geometry_checks(ref_keys, mean_coords)
        # the same two numbers on a genuine replicate, as the baseline.
        # A prediction is not ideal geometry either, so only the difference
        # between these two says what the averaging did.
        bond_rep, ca_dev_rep = geometry_checks(ref_keys, aligned[nearest])

        # weighted means of the per-replicate numbers (a different quantity)
        per_rep = [catalytic(ref_keys, c) for c in aligned]
        h_w = n_w = 0.0
        for cl, w in zip(clusters, weights):
            h_w += w * float(np.mean([per_rep[i][0] for i in cl]))
            n_w += w * float(np.mean([per_rep[i][1] for i in cl]))
        pl = {}
        for k, (rep, _, _, _, _, _, _) in enumerate(usable):
            c = conf.get(f"{name}__rep{rep:03d}", {})
            if 'plddt' in c:
                pl[k] = float(c['plddt'])
        pl_w = ''
        if pl:
            acc, tot = 0.0, 0.0
            for cl, w in zip(clusters, weights):
                vals = [pl[i] for i in cl if i in pl]
                if vals:
                    acc += w * float(np.mean(vals)); tot += w
            pl_w = round(acc / tot, 4) if tot else ''
        hyd_all = [h for h, _ in per_rep if h == h]

        flag = ''
        if ca_dev - ca_dev_rep > args.strain_warn:
            flag = (f"averaging strained the backbone by "
                    f"{ca_dev - ca_dev_rep:.2f} A beyond the replicate")
            warned += 1

        rows.append({
            'name': name, 'folds': n, 'folds_compared': m,
            'n_clusters': len(clusters),
            'cluster_weights': ' '.join(f"{w:.2f}" for w in weights),
            'largest_cluster_fraction': round(weights[0], 3),
            'representative': os.path.basename(mean_path),
            'chosen_replicate': os.path.basename(usable[chosen_idx][1]),
            'chosen_by': args.representative,
            'plddt_chosen': (round(per_rep_plddt[chosen_idx], 4)
                             if per_rep_plddt[chosen_idx] == per_rep_plddt[chosen_idx] else ''),
            'rmsd_chosen': (round(per_rep_rmsd[chosen_idx], 3)
                            if per_rep_rmsd[chosen_idx] == per_rep_rmsd[chosen_idx] else ''),
            'plddt_median': (round(float(np.nanmedian(per_rep_plddt)), 4)
                             if np.any(~np.isnan(per_rep_plddt)) else ''),
            'rmsd_median': (round(float(np.nanmedian(per_rep_rmsd)), 3)
                            if np.any(~np.isnan(per_rep_rmsd)) else ''),
            'rmsd_sd': (round(float(np.nanstd(per_rep_rmsd)), 3)
                        if np.sum(~np.isnan(per_rep_rmsd)) > 1 else ''),
            'cluster_share': dens['share'],
            'n_modes': dens['n_modes'],
            'second_mode_at': dens['second_at'],
            'density_bandwidth': dens['bandwidth'],
            'nearest_replicate': os.path.basename(usable[nearest][1]),
            'hydride_on_mean': round(h_mean, 2) if h_mean == h_mean else '',
            'n10_on_mean': round(n_mean, 2) if n_mean == n_mean else '',
            'hydride_weighted_mean': round(h_w, 2) if h_w == h_w else '',
            'n10_weighted_mean': round(n_w, 2) if n_w == n_w else '',
            'plddt_weighted_mean': pl_w,
            'hydride_sd': round(statistics.pstdev(hyd_all), 3) if len(hyd_all) > 1 else '',
            'plddt_sd': round(statistics.pstdev(list(pl.values())), 4) if len(pl) > 1 else '',
            'bond_c11_n10': round(bond, 3) if bond == bond else '',
            'bond_c11_n10_replicate': round(bond_rep, 3) if bond_rep == bond_rep else '',
            'ca_ca_max_dev': round(ca_dev, 3),
            'ca_ca_max_dev_replicate': round(ca_dev_rep, 3),
            'strain_from_averaging': round(ca_dev - ca_dev_rep, 3),
            'mean_vs_rep_max': round(mean_vs_rep, 3),
            'warning': flag,
        })
        pch = per_rep_plddt[chosen_idx]
        rch = per_rep_rmsd[chosen_idx]
        print(f"{name:<22} {m} reps -> {len(clusters)} cluster(s) "
              f"[{' '.join(f'{w:.0%}' for w in weights)}] | chose "
              f"{os.path.basename(usable[chosen_idx][1]).split('__')[-1]:<12} "
              f"pLDDT {pch:.3f}" + (f" | RMSD {rch:.3f} A" if rch == rch else "")
              + f" | hydride {per_rep_vals[chosen_idx][2]:.2f} A"
              + (f" | [!] {flag}" if flag else ""))

    fields = ['name', 'folds', 'folds_compared', 'n_clusters', 'cluster_weights',
              'largest_cluster_fraction', 'representative', 'chosen_replicate',
              'chosen_by', 'plddt_chosen', 'rmsd_chosen', 'plddt_median',
              'rmsd_median', 'rmsd_sd', 'cluster_share', 'n_modes',
              'second_mode_at', 'density_bandwidth', 'nearest_replicate',
              'hydride_on_mean', 'n10_on_mean', 'hydride_weighted_mean',
              'n10_weighted_mean', 'plddt_weighted_mean', 'hydride_sd', 'plddt_sd',
              'bond_c11_n10', 'bond_c11_n10_replicate', 'ca_ca_max_dev',
              'ca_ca_max_dev_replicate', 'strain_from_averaging',
              'mean_vs_rep_max', 'warning']
    with open(args.out_tsv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    frac = [r['largest_cluster_fraction'] for r in rows
            if isinstance(r['largest_cluster_fraction'], float)]
    dev = [r['ca_ca_max_dev'] for r in rows if isinstance(r['ca_ca_max_dev'], float)]
    print(f"\n{len(rows)} structures written to {args.out_dir}")
    if frac:
        print(f"largest cluster: median {statistics.median(frac):.0%}, smallest {min(frac):.0%}")
    if dev:
        print(f"backbone strain from averaging: median {statistics.median(dev):.3f} A, "
              f"worst {max(dev):.3f} A")
    if warned:
        print(f"[!] {warned} design(s) exceeded --strain-warn {args.strain_warn} A - "
              f"see the warning column")
    print(f"[ok] {args.out_tsv}")
    print("Next:  bash 06_esmfold_check.sh  and  bash 07_select.sh")


if __name__ == '__main__':
    main()
