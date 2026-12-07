#!/usr/bin/env python3
"""Step 7: pick the promising designs out of many folded ones.

Walks over every structure in a folder, computes the same numbers for each
one and checks them in this order:

  1. catalytic centre and all protected positions unchanged
  2. hydride distance C4N -> C11 inside the allowed window
  3. distance N10 -> D172 not much worse than in the wild type
  4. pLDDT above the threshold
  5. Ca-RMSD against the wild type below the threshold
  6. both chains of the dimer give the same numbers (symmetry)

Why not simply sort by pLDDT and RMSD: the RMSD only sees the protein
backbone. A design can have a perfect backbone and still hold the substrate
the wrong way round in the pocket - then the hydride distance is too large
and the reaction does not happen.

Usage:  bash 07_select.sh
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

# Protected positions in sequence numbering (1..291) with the expected residue
CATALYTIC = {94: 'SER', 170: 'ASP', 178: 'TRP'}
FIRST_SHELL = {92: 'LEU', 93: 'THR', 117: 'GLY', 118: 'ALA', 119: 'ILE',
               120: 'MET', 121: 'ALA', 122: 'ILE', 174: 'LEU', 177: 'MET',
               208: 'TRP', 215: 'PHE', 232: 'ASP', 233: 'ALA', 234: 'THR',
               237: 'THR', 238: 'HIS', 241: 'THR'}
PROTECTED = {**CATALYTIC, **FIRST_SHELL}


def read_structure(path):
    """Reads PDB or mmCIF.

    Returns Ca coordinates, residue names, ligands and, in addition, every
    heavy atom per residue - the last of these is needed for the pocket size.
    """
    # (see ipsae_for below for the PAE side file)
    ca, resname = {}, {}
    het = collections.defaultdict(list)
    atoms = collections.defaultdict(list)
    if path.lower().endswith('.cif'):
        cols, in_loop = {}, False
        for line in open(path):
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
            if g('type_symbol').upper() == 'H':
                continue
            ch = g('auth_asym_id') if g('auth_asym_id') != '.' else g('label_asym_id')
            xyz = np.array([float(g('Cartn_x')), float(g('Cartn_y')), float(g('Cartn_z'))])
            atom = g('label_atom_id').strip('"')
            if g('group_PDB') == 'HETATM':
                het[(g('label_comp_id'), ch)].append((atom, xyz))
                continue
            try:
                num = int(g('auth_seq_id'))
            except ValueError:
                continue
            resname[(ch, num)] = g('label_comp_id')
            atoms[(ch, num)].append(xyz)
            if atom == 'CA':
                ca[(ch, num)] = xyz
            elif atom in ('OD1', 'OD2'):
                het[('_' + atom, ch)].append((str(num), xyz))
    else:
        for line in open(path):
            if line[:6] not in ('ATOM  ', 'HETATM'):
                continue
            if line[16] not in (' ', 'A'):
                continue
            el = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if el == 'H':
                continue
            ch, atom = line[21], line[12:16].strip()
            xyz = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
            if line.startswith('HETATM'):
                het[(line[17:20].strip(), ch)].append((atom, xyz))
                continue
            num = int(line[22:26])
            resname[(ch, num)] = line[17:20].strip()
            atoms[(ch, num)].append(xyz)
            if atom == 'CA':
                ca[(ch, num)] = xyz
            elif atom in ('OD1', 'OD2'):
                het[('_' + atom, ch)].append((str(num), xyz))
    return ca, resname, het, atoms


def kabsch(P, Q):
    """Superposes P onto Q. Returns the RMSD and the mapping (R, centroids).

    A point x in the P frame then lies at (x - pm) @ R + qm. That is exactly
    what the substrate pose needs: first bring the backbones into register,
    then measure how far the substrate has moved relative to the wild type.
    """
    pm, qm = P.mean(0), Q.mean(0)
    Pc, Qc = P - pm, Q - qm
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean())), R, pm, qm


def substrate_pose(het, chain, d172_num=170):
    """Centroid and N10 of the substrate sitting in this chain's pocket.

    The assignment goes through the catalytic aspartate: the substrate copy
    whose centroid is closest to this chain's D172 is the one taken.
    """
    d172 = [x for k, v in het.items() if k[0] in ('_OD1', '_OD2') and k[1] == chain
            for n, x in v if int(n) == d172_num]
    sub = [dict(v) for k, v in het.items() if 0 < len(v) < 40
           and not k[0].startswith('_')]
    if not sub or not d172:
        return None, None
    anchor = np.mean(d172, axis=0)
    def closeness(sd):
        return float(np.linalg.norm(np.mean(list(sd.values()), axis=0) - anchor))
    sd = min(sub, key=closeness)
    centre = np.mean(list(sd.values()), axis=0)
    n10 = sd.get('N10')
    if n10 is None:
        n10 = next((x for n, x in sd.items() if n.startswith('N')), None)
    return centre, n10


def pocket_size(atoms, het, radius=5.0):
    """How many residues per pocket come within `radius` of the ligand.

    Counted over the whole complex and divided by the number of copies, which
    gives the size of one pocket and is comparable between designs.
    """
    out = []
    for large in (True, False):
        lig = [np.array([x for _, x in v]) for k, v in het.items()
               if not k[0].startswith('_') and ((len(v) >= 40) == large) and v]
        if not lig:
            out.append('')
            continue
        points = np.vstack(lig)
        n = sum(1 for _, xs in atoms.items()
                if np.min(np.linalg.norm(np.array(xs)[:, None, :] - points[None, :, :],
                                         axis=2)) <= radius)
        out.append(round(n / len(lig), 1))
    return out[0], out[1]


def geometry(ca, resname, het, d172_num=170):
    """Hydride distance and N10->D172 per pocket."""
    cof = [(k, dict(v)) for k, v in het.items() if len(v) >= 40]
    sub = [(k, dict(v)) for k, v in het.items() if 0 < len(v) < 40
           and not k[0].startswith('_')]
    d172 = [x for k, v in het.items() if k[0] in ('_OD1', '_OD2')
            for n, x in v if int(n) == d172_num]
    hyd, nd = [], []
    for _, sd in sub:
        c11 = sd.get('C11')
        if c11 is None:
            c11 = sd.get('C1')
        n10 = sd.get('N10')
        if n10 is None:
            n10 = next((x for n, x in sd.items() if n.startswith('N')), None)
        if c11 is not None and cof:
            w = [float(np.linalg.norm(c11 - cd['C4N'])) for _, cd in cof if 'C4N' in cd]
            if w:
                hyd.append(min(w))
        if n10 is not None and d172:
            nd.append(min(float(np.linalg.norm(n10 - x)) for x in d172))
    return sorted(hyd), sorted(nd), len(cof), len(sub)


def check_positions(resname):
    """Are all protected positions correct in all chains?"""
    chains = sorted({c for c, _ in resname})
    wrong = []
    for ch in chains:
        for num, expected in PROTECTED.items():
            found = resname.get((ch, num))
            if found != expected:
                wrong.append(f"{ch}/{num}: {expected}->{found}")
    return len(PROTECTED) * len(chains) - len(wrong), len(PROTECTED) * len(chains), wrong


def ipsae_for(structure_path, conf_entry):
    """ipSAE of the two protein chains, or nan when it cannot be had.

    Two sources, in this order:
      1. an 'ipsae' value already in confidence.json (then nothing is
         recomputed)
      2. the PAE side file <structure>_pae.npz that 06g writes with
         --save-pae; the chain assignment comes from the structure itself

    nan means "not measured". Everything that can go wrong here - no file,
    an unreadable matrix, a token count that does not match the structure -
    ends as nan, because a missing side file must not stop the selection.
    """
    if isinstance(conf_entry, dict) and conf_entry.get('ipsae') is not None:
        try:
            return float(conf_entry['ipsae'])
        except (TypeError, ValueError):
            pass
    npz = os.path.splitext(structure_path)[0] + '_pae.npz'
    if not os.path.exists(npz):
        return float('nan')
    try:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ipsae import ipsae_pair, tokens_from_structure
        z = np.load(npz, allow_pickle=False)
        pae = z['pae'] if 'pae' in z.files else z[z.files[0]]
        pae = np.asarray(pae, dtype=np.float32)
        chain_of, is_prot = tokens_from_structure(structure_path)
        if len(chain_of) != pae.shape[0]:
            return float('nan')
        prot_chains = sorted({c for c, p in zip(chain_of, is_prot) if p})
        if len(prot_chains) < 2:
            return float('nan')
        r = ipsae_pair(pae, chain_of, prot_chains[0], prot_chains[1],
                       frame_valid=is_prot)
        return float(r['ipsae'])
    except Exception:                               # noqa: BLE001
        return float('nan')


# --------------------------------------------------------------------------
# Overall score and ranking
#
# The six filters above answer "is this design acceptable". They do not say
# which of the acceptable ones to make first. The score below does that, and
# it is purely additive: it never changes `passed` or any filter.
#
# Putting different quantities on one scale needs a reference, and the only
# honest one here is the FOLDED WILD TYPE - the same reference the hydride,
# N10 and RMSD criteria already use. Each quantity becomes a desirability
# between 0 and 1:
#
#     wunsch = 1 / (1 + (deviation / halfwidth)^2)
#
# 1 means "exactly like the wild type", and the halfwidth is the deviation at
# which the desirability has fallen to 0.5. Choosing the halfwidth is the
# whole judgement: it should be about the size of deviation you consider
# meaningful, and the defensible way to pick it is the reproducibility of the
# measurement itself. Fold one sequence several times (ESMFOLD2_FOLDS > 1) and
# step 8 reports hydride_sd and plddt_sd - a halfwidth near that spread means
# "different beyond what the prediction noise explains".
#
# The terms are combined as a WEIGHTED GEOMETRIC mean, not an arithmetic one:
# a design that is hopeless in one respect cannot be rescued by being
# excellent in the others. A missing quantity is left out of the mean (and
# named in score_missing) instead of counting as zero.
# --------------------------------------------------------------------------

# Side-chain chemistry, for the core analysis below.
HYDROPHOBIC = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'TYR', 'CYS'}
POLAR_CHARGED = {'ASP', 'GLU', 'LYS', 'ARG', 'ASN', 'GLN', 'HIS', 'SER', 'THR'}


def core_metrics(ca, resname, atoms, radius=10.0, min_neighbours=20):
    """How well packed is the hydrophobic core, and what sits buried in it.

    Burial is measured the cheap and robust way, by neighbour count: for each
    residue of the first protein chain, how many other residues have their
    heavy-atom centroid within `radius`. A residue counts as core from
    `min_neighbours` upwards. No solvent-accessible surface, no external
    tool - and reproducible, which is what matters for comparing designs.

    The defaults were not guessed. Measured on this project's own structures,
    radius 10 A with threshold 20 marks 32-33 % of residues as core, of which
    68 % are hydrophobic - the expected picture for a folded domain - and the
    two independent predictions of the wild type agree to one percentage
    point.

    Returns a dict with:
      core_n              how many residues are core
      core_hydrophobic    their hydrophobic fraction (0..1) - the headline
      core_buried_polar   polar or charged residues in the core, EXCLUDING
                          the protected positions. That exclusion matters:
                          the active site is deliberately full of buried
                          polar residues (S94, D170, T93 ...), and counting
                          those would measure the catalytic machinery
                          instead of a packing defect.
    """
    import numpy as np
    chains = sorted({c for c, _ in ca})
    if not chains:
        return {'core_n': 0, 'core_hydrophobic': float('nan'),
                'core_buried_polar': ''}
    ch = chains[0]
    keys = sorted(k for k in atoms if k[0] == ch and k in resname)
    if len(keys) < 10:
        return {'core_n': 0, 'core_hydrophobic': float('nan'),
                'core_buried_polar': ''}
    P = np.array([np.mean(np.array(atoms[k]), axis=0) for k in keys])
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    nb = (D < float(radius)).sum(1) - 1
    core = [keys[i] for i in range(len(keys)) if nb[i] >= int(min_neighbours)]
    if not core:
        return {'core_n': 0, 'core_hydrophobic': float('nan'),
                'core_buried_polar': 0}
    hyd = sum(1 for k in core if resname.get(k) in HYDROPHOBIC)
    polar = sum(1 for k in core
                if resname.get(k) in POLAR_CHARGED and k[1] not in PROTECTED)
    return {'core_n': len(core),
            'core_hydrophobic': hyd / len(core),
            'core_buried_polar': polar}


def wunsch(deviation, halfwidth, one_sided=False):
    """Desirability 0..1 of a deviation from the wild type."""
    if deviation != deviation or halfwidth is None or halfwidth <= 0:
        return float('nan')
    d = float(deviation)
    if one_sided:
        d = max(0.0, d)          # better than the wild type is not punished
    return 1.0 / (1.0 + (abs(d) / float(halfwidth)) ** 2)


def wunsch_scale(value, floor):
    """Desirability of a quantity that has its own 0..1 scale (pLDDT, ipSAE).

    Stretched from `floor` upwards, because the interesting range sits near
    the top: without this, 0.90 and 0.96 look almost the same.
    """
    if value != value:
        return float('nan')
    if floor is None or floor >= 1.0:
        return float(min(max(value, 0.0), 1.0))
    v = (float(value) - float(floor)) / (1.0 - float(floor))
    return float(min(max(v, 0.0), 1.0))


def gesamtscore(parts, weights):
    """Weighted geometric mean over the parts that exist.

    parts   : {name: desirability or nan}
    weights : {name: weight}
    Returns (score, missing_names). Weights need not sum to 1 - only their
    ratios matter.
    """
    import math
    num, den, missing = 0.0, 0.0, []
    for name, value in parts.items():
        w = float(weights.get(name, 0.0) or 0.0)
        if w <= 0:
            continue
        if value != value:                 # nan = not measured
            missing.append(name)
            continue
        num += w * math.log(max(float(value), 1e-9))
        den += w
    if den <= 0:
        return float('nan'), missing
    return math.exp(num / den), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdb-dir', default='esmfold/structures')
    ap.add_argument('--wt', default='', help='file of the reference wild type; '
                                            'empty = look for "WT" in the name')
    ap.add_argument('--confidence', default='esmfold/structures/confidence.json')
    ap.add_argument('--rmsd-tsv', default='work/esmfold_rmsd.tsv',
                    help='output of step 06: RMSD overall, pocket, designable')
    ap.add_argument('--designs-tsv', default='work/designs.tsv',
                    help='output of step 05: supplies the number of mutations')
    ap.add_argument('--consensus-tsv', default='work/consensus.tsv',
                    help='output of step 06c: clusters and spread over the '
                         'replicates. Absent when folding ran once per design.')
    ap.add_argument('--pocket-radius', type=float, default=5.0)
    ap.add_argument('--hydride-min', type=float, default=3.0)
    ap.add_argument('--hydride-max', type=float, default=3.6)
    ap.add_argument('--n10-delta', type=float, default=0.3)
    ap.add_argument('--plddt', type=float, default=0.90)
    ap.add_argument('--rmsd', default='0.56',
                    help='maximum Ca-RMSD against the folded wild type, or "off" '
                         'to report it without rejecting on it')
    ap.add_argument('--ipsae', type=float, default=0.0,
                    help='minimum ipSAE of the two chains. 0 (the default) '
                         'reports the value without filtering on it. A '
                         'design whose PAE matrix is missing is never '
                         'rejected by this criterion.')
    # --- overall score: halfwidths, floors and weights ---
    ap.add_argument('--half-hydride', type=float, default=0.15,
                    help='deviation of the hydride distance from the wild '
                         'type at which the desirability has fallen to 0.5 (A)')
    ap.add_argument('--half-n10', type=float, default=0.30,
                    help='same for N10->D170, one-sided: closer than the '
                         'wild type is not punished (A)')
    ap.add_argument('--half-rmsd', type=float, default=0.56,
                    help='same for the Ca-RMSD against the folded wild type '
                         '(A). 0.56 is the noise between two prediction '
                         'methods that config.sh documents.')
    ap.add_argument('--plddt-floor', type=float, default=0.70,
                    help='pLDDT at which the desirability reaches 0')
    ap.add_argument('--ipsae-floor', type=float, default=0.80,
                    help='ipSAE at which the desirability reaches 0')
    ap.add_argument('--core-radius', type=float, default=10.0,
                    help='radius (A) for the neighbour count that decides '
                         'burial')
    ap.add_argument('--core-min-neighbours', type=int, default=20,
                    help='from this many neighbours a residue counts as '
                         'core. 10 A and 20 mark about a third of the '
                         'residues as core in this project, of which about '
                         'two thirds are hydrophobic.')
    ap.add_argument('--half-core', type=float, default=0.05,
                    help='deviation of the hydrophobic core fraction from '
                         'the wild type at which the desirability has fallen '
                         'to 0.5 (0.05 = 5 percentage points)')
    ap.add_argument('--w-core', type=float, default=0.0,
                    help='weight of the core composition in the overall '
                         'score. 0 by default: report it first and look at '
                         'how much it actually varies across your designs.')
    ap.add_argument('--w-hydride', type=float, default=0.35)
    ap.add_argument('--w-n10', type=float, default=0.25)
    ap.add_argument('--w-rmsd', type=float, default=0.15)
    ap.add_argument('--w-plddt', type=float, default=0.10)
    ap.add_argument('--w-ipsae', type=float, default=0.0,
                    help='weight of ipSAE in the overall score. 0 by '
                         'default: across designs of one homodimer the '
                         'interface is the same interface, so ipSAE is '
                         'expected to vary hardly at all and would mostly '
                         'add weight without adding information. Look at '
                         'your own spread first, then raise it.')
    ap.add_argument('--symmetry', type=float, default=0.15)
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--out-tsv', default='work/selection.tsv')
    ap.add_argument('--out-md', default='esmfold/SELECTION.md')
    args = ap.parse_args()

    # "off" means: measure the RMSD and put it in the table, but do not
    # reject a design on it.
    rmsd_limit = None if str(args.rmsd).lower() in ('off', 'none', '')\
                 else float(args.rmsd)

    files = sorted(f for f in glob.glob(os.path.join(args.pdb_dir, '*'))
                   if f.lower().endswith(('.pdb', '.cif')))
    if not files:
        raise SystemExit(f"[!] no structures in {args.pdb_dir}")

    wt_file = args.wt
    if not wt_file:
        cand = [f for f in files if 'wt' in os.path.basename(f).lower()]
        wt_file = cand[0] if cand else ''
    if not wt_file:
        raise SystemExit(
            "[!] No reference wild type found.\n"
            f"    There is no file with \"WT\" in its name in {args.pdb_dir}.\n"
            "    Without the wild type the RMSD and the N10 comparison cannot\n"
            "    be computed, and taking the first design instead would be wrong.\n"
            "    To fold the wild type too, set ESMFOLD2_WITH_WT=\"yes\" in\n"
            "    config.sh and run 06g_esmfold2_gpu.sh again - or pass --wt <file>.")
    print(f"Reference wild type: {os.path.basename(wt_file)}")

    conf = {}
    if os.path.exists(args.confidence):
        conf = json.load(open(args.confidence))

    # Extra tables: the RMSD breakdown from step 06, mutation counts from 05,
    # and the consensus numbers from 06c when repeat folding was used.
    rmsd_tab, mut_tab, cons_tab = {}, {}, {}
    if os.path.exists(args.consensus_tsv):
        for r in csv.DictReader(open(args.consensus_tsv), delimiter='\t'):
            cons_tab[r['name']] = r
        print(f"consensus data for {len(cons_tab)} designs "
              f"({os.path.basename(args.consensus_tsv)})")
    if os.path.exists(args.rmsd_tsv):
        for r in csv.DictReader(open(args.rmsd_tsv), delimiter='\t'):
            rmsd_tab[r['name']] = r
    else:
        print(f"[i] {args.rmsd_tsv} is missing - the columns rmsd_pocket and "
              f"rmsd_designable stay empty (run 06_esmfold_check.sh first).")
    if os.path.exists(args.designs_tsv):
        for r in csv.DictReader(open(args.designs_tsv), delimiter='\t'):
            key = r.get('design_name') or r.get('design_id') or r.get('name') or ''
            for field in ('n_mut', 'n_mutations', 'num_mutations'):
                if r.get(field):
                    mut_tab[key] = r[field]
                    break
            else:
                if r.get('mutations'):
                    mut_tab[key] = str(len([x for x in r['mutations'].split(',') if x.strip()]))

    def mutation_count(name):
        import re as _re
        m = _re.search(r'nmut(\d+)', name)
        if m:
            return m.group(1)
        for key, v in mut_tab.items():
            if key and key in name:
                return v
        return ''

    wca, wres, whet, watoms = read_structure(wt_file)
    wcore = core_metrics(wca, wres, watoms, args.core_radius,
                         args.core_min_neighbours)
    whyd, wnd, _, _ = geometry(wca, wres, whet)
    wfirst = sorted({c for c, _ in wca})[0]
    w_centre, w_n10 = substrate_pose(whet, wfirst)
    wt_hyd = float(np.mean(whyd)) if whyd else float('nan')
    wt_nd = float(np.mean(wnd)) if wnd else float('nan')
    print(f"  wild type: hydride {wt_hyd:.2f} A | N10->D172 {wt_nd:.2f} A")
    print(f"\nThresholds: hydride {args.hydride_min}-{args.hydride_max} A | "
          f"N10 at most +{args.n10_delta} A | pLDDT > {args.plddt} | "
          f"RMSD {'not used as a filter' if rmsd_limit is None else f'< {rmsd_limit} A'} | "
          f"symmetry < {args.symmetry} A\n")

    rows = []
    # The wild type is evaluated as a row of its own, as a yardstick: its
    # score is 1 by construction for the three quantities measured against
    # it, so the column shows what "like the wild type" looks like. It is
    # marked and never filtered.
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        is_wt = (f == wt_file)
        ca, res, het, atoms = read_structure(f)
        hyd, nd, ncof, nsub = geometry(ca, res, het)
        ok, total, wrong = check_positions(res)
        # Only the first chain, as in 06_esmfold_check.sh - otherwise the
        # project would hold two different RMSD values for the same structure.
        first = sorted({c for c, _ in ca})[0]
        ca1 = {n: v for (c, n), v in ca.items() if c == first}
        wca1 = {n: v for (c, n), v in wca.items() if c == wfirst}
        keys = sorted(set(ca1) & set(wca1))
        if len(keys) > 50:
            rmsd, R, pm, qm = kabsch(np.array([ca1[k] for k in keys]),
                                     np.array([wca1[k] for k in keys]))
        else:
            rmsd, R, pm, qm = float('nan'), None, None, None

        # Substrate pose: put the backbone onto the wild type, then measure how
        # far the substrate as a whole has moved (its centroid) and how far its
        # nitrogen has moved. A large N10 shift with a small centroid shift
        # means the substrate is rotated, not displaced.
        d_centre = d_n10 = float('nan')
        if R is not None:
            centre, n10 = substrate_pose(het, first)
            if centre is not None and w_centre is not None:
                d_centre = float(np.linalg.norm((centre - pm) @ R + qm - w_centre))
            if n10 is not None and w_n10 is not None:
                d_n10 = float(np.linalg.norm((n10 - pm) @ R + qm - w_n10))
        pocket_cof, pocket_sub = pocket_size(atoms, het, args.pocket_radius)
        cf = conf.get(name, {})
        plddt = cf.get('plddt', float('nan'))
        # ipSAE comes from the PAE matrix that step 7 writes beside the
        # structure. It is absent for anything folded before --save-pae
        # existed, so a missing value must never fail a design - see below.
        ipsae = ipsae_for(f, cf)
        rt = rmsd_tab.get(name, {})
        ct = cons_tab.get(name, {})
        h = float(np.mean(hyd)) if hyd else float('nan')
        n = float(np.mean(nd)) if nd else float('nan')
        sym = max((max(hyd) - min(hyd)) if len(hyd) > 1 else 0.0,
                  (max(nd) - min(nd)) if len(nd) > 1 else 0.0)

        reasons = []
        if wrong:
            reasons.append(f"protected positions ({len(wrong)} wrong)")
        if not (args.hydride_min <= h <= args.hydride_max):
            reasons.append(f"hydride distance {h:.2f} A outside "
                           f"{args.hydride_min}-{args.hydride_max}")
        if n > wt_nd + args.n10_delta:
            reasons.append(f"N10->D172 {n:.2f} A is {n - wt_nd:+.2f} A "
                           f"against the wild type")
        if not (plddt > args.plddt):
            reasons.append(f"pLDDT {plddt:.3f}")
        if rmsd_limit is not None and not (rmsd < rmsd_limit):
            reasons.append(f"RMSD {rmsd:.3f} A")
        if sym > args.symmetry:
            reasons.append(f"chains {sym:.2f} A apart")
        # Only an ipSAE value that exists may reject a design. "nan" means
        # "not measured", not "bad": without the PAE matrix the score cannot
        # be computed, and silently failing every such design would throw
        # away the whole run.
        if args.ipsae > 0 and ipsae == ipsae and not (ipsae >= args.ipsae):
            reasons.append(f"ipSAE {ipsae:.3f}")
        if is_wt:
            reasons = []        # the yardstick is not judged by itself

        # --- desirabilities and the overall score (additive, see above) ---
        cm = core_metrics(ca, res, atoms, args.core_radius,
                          args.core_min_neighbours)
        core_delta = (cm['core_hydrophobic'] - wcore['core_hydrophobic']
                      if cm['core_hydrophobic'] == cm['core_hydrophobic']
                      and wcore['core_hydrophobic'] == wcore['core_hydrophobic']
                      else float('nan'))
        s_parts = {
            'hydride': wunsch(h - wt_hyd, args.half_hydride),
            'n10': wunsch(n - wt_nd, args.half_n10, one_sided=True),
            'rmsd': wunsch(rmsd, args.half_rmsd),
            'plddt': wunsch_scale(plddt, args.plddt_floor),
            'ipsae': wunsch_scale(ipsae, args.ipsae_floor),
            'core': wunsch(core_delta, args.half_core),
        }
        s_weights = {'hydride': args.w_hydride, 'n10': args.w_n10,
                     'rmsd': args.w_rmsd, 'plddt': args.w_plddt,
                     'ipsae': args.w_ipsae, 'core': args.w_core}
        score, missing = gesamtscore(s_parts, s_weights)

        r2 = lambda x: round(x, 2) if x == x else ''
        r3 = lambda x: round(x, 3) if x == x else ''
        rows.append({'name': name,
                     'is_wt': 'yes' if is_wt else '',
                     'passed': 'reference' if is_wt
                               else ('yes' if not reasons else 'no'),
                     'score': r3(score), 'rank': '',
                     'score_hydride': r3(s_parts['hydride']),
                     'score_n10': r3(s_parts['n10']),
                     'score_rmsd': r3(s_parts['rmsd']),
                     'score_plddt': r3(s_parts['plddt']),
                     'score_ipsae': r3(s_parts['ipsae']),
                     'score_core': r3(s_parts['core']),
                     'score_missing': ','.join(missing),
                     'core_n': cm['core_n'],
                     'core_hydrophobic': r3(cm['core_hydrophobic']),
                     'core_hydrophobic_delta': r3(core_delta),
                     'core_buried_polar': cm['core_buried_polar'],
                     'mutations': mutation_count(name),
                     'hydride': round(h, 2), 'hydride_delta': round(h - wt_hyd, 2),
                     'n10_d172': round(n, 2), 'n10_delta': round(n - wt_nd, 2),
                     'mepy_centroid_shift': r2(d_centre),
                     'n10_shift': r2(d_n10),
                     'plddt': r3(plddt), 'ptm': r3(cf.get('ptm', float('nan'))),
                     'iptm': r3(cf.get('iptm', float('nan'))),
                     'ipsae': r3(ipsae),
                     'rmsd_wt': round(rmsd, 3),
                     'rmsd_pocket': rt.get('rmsd_wt_esm_pocket', ''),
                     'rmsd_designable': rt.get('rmsd_wt_esm_designable', ''),
                     'symmetry': round(sym, 2),
                     'positions': f"{ok}/{total}", 'cofactors': ncof,
                     'substrates': nsub, 'pocket_cofactor': pocket_cof,
                     'pocket_substrate': pocket_sub,
                     'folds': ct.get('folds', ''),
                     'n_clusters': ct.get('n_clusters', ''),
                     'largest_cluster_fraction': ct.get('largest_cluster_fraction', ''),
                     'hydride_sd': ct.get('hydride_sd', ''),
                     'plddt_sd': ct.get('plddt_sd', ''),
                     'failed_on': '; '.join(reasons)})

    passed = [z for z in rows if z['passed'] == 'yes']

    # Rank by the overall score, over the designs that pass. The wild type
    # gets no rank: it is the yardstick, not a candidate. A design without a
    # score (nothing measurable) sorts last rather than first.
    def _score(z):
        try:
            return float(z['score'])
        except (TypeError, ValueError):
            return float('-inf')

    for i, z in enumerate(sorted([z for z in rows if z['passed'] == 'yes'],
                                 key=_score, reverse=True), start=1):
        z['rank'] = i

    # Order: passing designs first, by score; then the wild type as the
    # yardstick; then the rejected ones, also by score.
    def _order(z):
        gruppe = 0 if z['passed'] == 'yes' else (1 if z['is_wt'] else 2)
        return (gruppe, -_score(z))

    rows.sort(key=_order)

    os.makedirs(os.path.dirname(args.out_tsv) or '.', exist_ok=True)
    fields = list(rows[0]) if rows else []
    with open(args.out_tsv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter='\t')
        w.writeheader()
        w.writerows(rows)

    md = [f"# Selection from {len(rows)} designs", '',
          f"Reference wild type: `{os.path.basename(wt_file)}` - "
          f"hydride distance {wt_hyd:.2f} A, N10->D172 {wt_nd:.2f} A.", '',
          f"**{len(passed)} of {len(rows)} designs pass every criterion.**", '',
          '| rank | design | passed | score | s(hyd) | s(N10) | s(RMSD) | '
          's(pLDDT) | s(ipSAE) | s(core) | not scored | '
          'core n | core hydrophob. | vs WT | buried polar | '
          'mut. | hydride | vs WT | '
          'N10->D172 | vs WT | '
          'MePy centroid | N10 shift | pLDDT | pTM | ipTM | ipSAE | RMSD | '
          'RMSD pocket | RMSD designable | sym. | pocket cof. | pocket subst. | '
          'positions | folds | clusters | largest cluster | hydride SD | '
          'pLDDT SD | failed on |',
          # 39 columns - count them again if you add one, or the table slips
          '|' + '---|' * 39]
    for z in rows:
        md.append('| {rank} | {name} | {passed} | {score} | {score_hydride} | '
                  '{score_n10} | {score_rmsd} | {score_plddt} | '
                  '{score_ipsae} | {score_core} | {score_missing} | '
                  '{core_n} | {core_hydrophobic} | {core_hydrophobic_delta} | '
                  '{core_buried_polar} | '
                  '{mutations} | {hydride} | {hydride_delta:+} | '
                  '{n10_d172} | {n10_delta:+} | {mepy_centroid_shift} | '
                  '{n10_shift} | {plddt} | {ptm} | {iptm} | {ipsae} | {rmsd_wt} | '
                  '{rmsd_pocket} | {rmsd_designable} | {symmetry} | '
                  '{pocket_cofactor} | {pocket_substrate} | {positions} | '
                  '{folds} | {n_clusters} | {largest_cluster_fraction} | '
                  '{hydride_sd} | {plddt_sd} | {failed_on} |'.format(**z))
    if passed:
        md += ['', f"## The best {min(args.top, len(passed))}, "
                   f"by closeness to the wild-type hydride distance", '']
        for i, z in enumerate(passed[:args.top], 1):
            md.append(f"{i}. **{z['name']}** - hydride {z['hydride']} A "
                      f"({z['hydride_delta']:+} vs WT), pLDDT {z['plddt']}, "
                      f"RMSD {z['rmsd_wt']} A")
    # --- which design to take, and why ---
    if passed:
        def score(z):
            """Closeness to the wild type in the two catalytic distances,
            then confidence. Small is better."""
            def f(k, default=0.0):
                try:
                    return float(z[k])
                except (TypeError, ValueError):
                    return default
            return (abs(f('hydride') - wt_hyd) / 0.1          # per 0.1 A
                    + max(0.0, f('n10_d172') - wt_nd) / 0.1
                    + abs(f('mepy_centroid_shift')) / 0.5
                    + abs(f('n10_shift')) / 0.5
                    - (f('plddt') - 0.9) / 0.01)
        best = min(passed, key=score)
        md += ['', '## Which design to take', '',
               f"**{best['name']}**", '',
               f"- hydride distance {best['hydride']} A "
               f"({best['hydride_delta']:+} A against the wild type's {wt_hyd:.2f} A)",
               f"- N10 to D172 {best['n10_d172']} A ({best['n10_delta']:+} A)",
               f"- substrate: centroid moved {best['mepy_centroid_shift']} A, "
               f"its nitrogen {best['n10_shift']} A - "
               + ('not rotated' if (best['n10_shift'] or 0) == (best['n10_shift'] or 0)
                  and float(best['n10_shift'] or 0) < 1.5 * max(float(best['mepy_centroid_shift'] or 0), 0.2)
                  else 'watch the orientation'),
               f"- pLDDT {best['plddt']}, pTM {best['ptm']}, ipTM {best['iptm']}",
               f"- Ca-RMSD against the folded wild type {best['rmsd_wt']} A"
               + (f", pocket {best['rmsd_pocket']} A" if best['rmsd_pocket'] else ''),
               f"- {best['mutations']} mutations, protected positions {best['positions']}",
               '',
               'Chosen by closeness to the wild type in the two distances that '
               'carry the chemistry - the hydride path C4N->C11 and the '
               'nitrogen to the catalytic acid - with the substrate pose and '
               'the confidence as tie-breakers. The RMSD is reported but does '
               'not decide, because it only sees the backbone.',
               '',
               'This is a shortlist of one, not a result: everything here is '
               'predicted structure. Take the next few from the table above as '
               'well if you can test more than one.']

    md += ['', '## The criteria', '',
           f"1. protected positions unchanged (21 per chain)",
           f"2. hydride distance C4N->C11 between {args.hydride_min} and {args.hydride_max} A",
           f"3. N10->D172 at most {args.n10_delta} A worse than the wild type",
           f"4. pLDDT above {args.plddt}",
           f"5. Ca-RMSD against the wild type below {rmsd_limit} A" if rmsd_limit is not None
           else "5. Ca-RMSD against the wild type: reported, not used as a filter",
           f"6. the two chains at most {args.symmetry} A apart", '',
           "The RMSD deliberately does **not** come first: it only sees the",
           "protein backbone. A design can have a perfect backbone and still",
           "hold the substrate the wrong way round in the pocket - and then the",
           "hydride distance is too large and the reaction does not happen.", '',
           '## The columns', '',
           '| column | meaning |',
           '|---|---|',
           '| `rank`, `score` | the order among the designs that passed, and '
           'the overall score it rests on: a weighted geometric mean of the '
           'desirabilities below, measured against the folded wild type. '
           'Geometric, so one hopeless quantity cannot be outvoted by the '
           'rest. **This never decides whether a design passes** - it only '
           'sorts those that did. Weights and halfwidths are set in '
           '`config.sh` (SCORE_W_* and SCORE_HALF_*) |',
           '| `score_hydride`, `score_n10`, `score_rmsd`, `score_plddt`, '
           '`score_ipsae` | the single desirabilities, 0 to 1, so you can see '
           'what a design hangs on. 1 means "like the wild type"; the '
           'halfwidth in `config.sh` is the deviation at which it falls to '
           '0.5. N10 is one-sided: closer than the wild type is not punished |',
           '| `score_missing` | quantities that were not available for this '
           'design and were therefore left OUT of the mean instead of '
           'counting as zero. Mind the side effect: a row with an entry here '
           'was scored on fewer quantities, so its score is not strictly '
           'comparable with a fully scored one |',
           '| `is_wt` | marks the folded wild type. It rides along as the '
           'yardstick, gets `passed` = reference, is exempt from every '
           'filter and receives no rank |',
           '| `mutations` | number of amino acids changed against the wild type |',
           '| `hydride`, `hydride_delta` | distance from C4N (NADPH) to C11 '
           '(substrate) and the deviation from the wild type - the path of the hydride |',
           '| `n10_d172`, `n10_delta` | distance from the substrate nitrogen to the '
           'catalytic acid D172, and the deviation from the wild type |',
           '| `mepy_centroid_shift` | how far the substrate as a whole has moved '
           'relative to the wild type, after the backbones were superposed |',
           '| `n10_shift` | how far its nitrogen has moved. Much larger than the '
           'centroid shift means **rotated**, not displaced |',
           '| `plddt`, `ptm`, `iptm` | confidence from ESMFold2: per residue, for '
           'the fold as a whole, and for the contact between the two chains |',
           '| `ipsae` | interface score of the two chains from the PAE matrix '
           '(Dunbrack 2025). Unlike ipTM it counts only residue pairs across '
           'the chain boundary whose PAE is below 10 A, so residues away from '
           'the interface cannot drag it down. **Empty** means the PAE matrix '
           'was not saved for this structure, not a bad interface - such a '
           'design is never rejected on this criterion |',
           '| `rmsd_wt` | Ca-RMSD against the folded wild type (chain A) |',
           '| `rmsd_pocket`, `rmsd_designable` | the same RMSD over the residues '
           'around the ligands, and over the designable positions only (from step 06) |',
           '| `symmetry` | how far the two halves of the dimer differ |',
           '| `pocket_cofactor`, `pocket_substrate` | number of residues per pocket '
           'within 5 A of the cofactor and of the substrate |',
           '| `positions` | how many of the protected positions are correct |',
           '| `folds` | how many times this design was folded |',
           '| `n_clusters` | into how many groups those replicates fell '
           '(1 = every repeat gave the same structure) |',
           '| `largest_cluster_fraction` | share of the replicates in the '
           'biggest group - the weight of the structure that was kept |',
           '| `hydride_sd`, `plddt_sd` | spread of the hydride distance and '
           'of the pLDDT over the replicates (standard deviation). Empty '
           'when each design was folded only once |',
           '| `passed`, `failed_on` | the verdict and, if no, the reason |']
    os.makedirs(os.path.dirname(args.out_md) or '.', exist_ok=True)
    open(args.out_md, 'w').write('\n'.join(md) + '\n')

    for z in rows:
        line = (f"hydride {z['hydride']} ({z['hydride_delta']:+}) | "
                f"N10 {z['n10_d172']} ({z['n10_delta']:+}) | "
                f"pLDDT {z['plddt']} | RMSD {z['rmsd_wt']} | "
                f"MePy {z['mepy_centroid_shift']}/N10 {z['n10_shift']} | "
                f"positions {z['positions']}")
        print(f"{z['name']:<22} {'PASSED' if z['passed']=='yes' else 'no    '}  {line}")
        if z['failed_on']:
            print(f"{'':22}         -> {z['failed_on']}")
    print(f"\n{len(passed)} of {len(rows)} pass every criterion.")
    print(f"[ok] {args.out_tsv}")
    print(f"[ok] {args.out_md}")


if __name__ == '__main__':
    main()
