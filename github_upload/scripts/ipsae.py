#!/usr/bin/env python3
"""ipSAE - interface score from the PAE matrix (Dunbrack 2025).

Why this exists: ipTM is dragged down by residues that are not part of the
interface at all, so two predictions with the same, well-formed interface can
get very different ipTM values. ipSAE looks only at residue pairs ACROSS the
chain boundary whose PAE is below a cutoff, and sizes its d0 by how many
residues actually pass that cutoff.

The formula follows the reference implementation (DunbrackLab/IPSAE2,
src/ipsae/scores.py, v0.1.13). For one direction - frames on chain 1,
scored residues on chain 2:

    mask_ij  = isfinite(PAE_ij) and PAE_ij <= pae_cutoff        (default 10 A)
    n0_i     = number of j passing the mask, counted PER FRAME i
    d0_i     = max(2.0, 1.24 * cbrt(max(n0_i, 1) - 15) - 1.8)
    score_i  = mean over passing j of  1 / (1 + (PAE_ij / d0_i)^2)
    ipSAE_12 = max over frames i of score_i

Note two things that are easy to get wrong:
  - score_i is a MEAN over the passing residues, not a sum.
  - the direction is the MAXIMUM over frames, and the final value for two
    chains of the same type is the MAXIMUM of the two directions, not the
    minimum.
PAE_ij is read as "error of scored residue j when the structure is aligned on
residue i", which is the convention of AlphaFold, Boltz and ESMFold2.

Only the PAE matrix and the chain assignment are needed. The reference
implementation uses coordinates solely to decide which chain PAIRS are worth
reporting (a heavy-atom contact within 5 A); it does not use them in the
score itself, and neither does this module.

Verified against the reference output of the original ipsae.py for the Boltz
prediction result-5OCM_MePy_NDP: see pruefe_ipsae() at the bottom.
"""

import numpy as np

PAE_CUTOFF = 10.0      # Angstrom; the reference default for AF3/Boltz-like PAE
MIN_D0 = 2.0           # d0 floor in v0.1.13 of the reference (was 1.0 before)


def d0_from_n(n):
    """d0 as in the reference: TM-score's length scaling, floored at 2 A."""
    n = max(float(n), 1.0)
    return max(MIN_D0, 1.24 * np.cbrt(n - 15.0) - 1.8)


def ipsae_direction(pae, frames_idx, scored_idx, pae_cutoff=PAE_CUTOFF):
    """One direction: frames on `frames_idx`, scored residues on `scored_idx`.

    Returns (score, n0, d0, mean_pae, best_frame) of the best frame, or
    (nan, 0, nan, nan, None) when no frame has a single residue under the
    cutoff - "no interface", which is NOT the same as a score of zero.
    """
    pae = np.asarray(pae, dtype=np.float64)
    best = (np.nan, 0, np.nan, np.nan, None)
    best_score = -1.0
    for i in frames_idx:
        row = pae[i, scored_idx]
        mask = np.isfinite(row) & (row <= pae_cutoff)
        n0 = int(mask.sum())
        if n0 == 0:
            continue
        d0 = d0_from_n(n0)
        vals = row[mask]
        score = float(np.mean(1.0 / (1.0 + (vals / d0) ** 2)))
        if score > best_score:
            best_score = score
            best = (score, n0, float(d0), float(np.mean(vals)), int(i))
    return best


def ipsae_pair(pae, chain_of, chain1, chain2, pae_cutoff=PAE_CUTOFF,
               frame_valid=None):
    """ipSAE for one chain pair, both directions.

    pae       : (n_token, n_token) matrix
    chain_of  : sequence of length n_token, the chain label of each token
    frame_valid: optional boolean mask of tokens usable as a frame. Ligand
                 atoms have no frame of their own; pass a mask to exclude
                 them when they are part of the matrix.
    Returns a dict with both directions and the final value (the maximum,
    for two chains of the same type).
    """
    chain_of = np.asarray(chain_of)
    idx1 = np.flatnonzero(chain_of == chain1)
    idx2 = np.flatnonzero(chain_of == chain2)
    if idx1.size == 0 or idx2.size == 0:
        raise ValueError(f"chain {chain1!r} or {chain2!r} is not in the matrix")

    f1, f2 = idx1, idx2
    if frame_valid is not None:
        fv = np.asarray(frame_valid, dtype=bool)
        f1 = idx1[fv[idx1]]
        f2 = idx2[fv[idx2]]

    s12, n12, d12, p12, b12 = ipsae_direction(pae, f1, idx2, pae_cutoff)
    s21, n21, d21, p21, b21 = ipsae_direction(pae, f2, idx1, pae_cutoff)

    both = [s for s in (s12, s21) if s == s]       # drop nan
    final = max(both) if both else float('nan')
    return {'ipsae': final, 'ipsae12': s12, 'ipsae21': s21,
            'n0_12': n12, 'n0_21': n21, 'd0_12': d12, 'd0_21': d21,
            'iPAE12': p12, 'iPAE21': p21,
            'best_frame12': b12, 'best_frame21': b21,
            'pae_cutoff': pae_cutoff}


def tokens_from_pdb(path, ligand_atom_tokens=True):
    """Token table in the order a cofolding model writes it: one token per
    protein residue, one per ligand heavy atom.

    Returns (chain_of, is_protein) as numpy arrays. is_protein doubles as the
    frame mask: a ligand atom carries no backbone frame.
    """
    AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
           'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
           'TYR', 'VAL', 'MSE'}
    chain_of, is_prot, seen = [], [], set()
    for line in open(path, errors='replace'):
        if line[:6] not in ('ATOM  ', 'HETATM'):
            continue
        resname = line[17:20].strip().upper()
        chain = line[21]
        atom = line[12:16].strip()
        element = line[76:78].strip().upper()
        if resname == 'HOH':
            continue
        if resname in AA3:
            if atom != 'CA':          # one token per residue
                continue
            chain_of.append(chain)
            is_prot.append(True)
        else:
            if element in ('H', 'D'):
                continue
            if not ligand_atom_tokens:
                continue
            chain_of.append(chain)
            is_prot.append(False)
        seen.add(chain)
    return np.array(chain_of), np.array(is_prot, dtype=bool)


def tokens_from_cif(path, ligand_atom_tokens=True):
    """Same token table as tokens_from_pdb, but for mmCIF - which is what
    ESMFold2 writes. The column order is read from the _atom_site header
    instead of being assumed: guessing it puts you one column off and the
    result is silently wrong.
    """
    AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
           'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP',
           'TYR', 'VAL', 'MSE'}
    cols = []
    for line in open(path, errors='replace'):
        s = line.strip()
        if s.startswith('_atom_site.'):
            cols.append(s.split('.', 1)[1])
    if not cols:
        raise ValueError(f"{path}: no _atom_site header found")
    idx = {n: i for i, n in enumerate(cols)}

    def pick(*names):
        for n in names:
            if n in idx:
                return idx[n]
        raise ValueError(f"{path}: none of {names} in the header")

    i_comp = pick('label_comp_id', 'auth_comp_id')
    i_atom = pick('label_atom_id', 'auth_atom_id')
    i_chain = pick('label_asym_id', 'auth_asym_id')
    i_elem = idx.get('type_symbol')

    chain_of, is_prot = [], []
    for line in open(path, errors='replace'):
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        f = line.split()
        if len(f) <= max(i_comp, i_atom, i_chain):
            continue
        comp = f[i_comp].strip('"').upper()
        atom = f[i_atom].strip('"')
        if comp == 'HOH':
            continue
        if comp in AA3:
            if atom != 'CA':
                continue
            chain_of.append(f[i_chain])
            is_prot.append(True)
        else:
            if i_elem is not None and f[i_elem].strip('"').upper() in ('H', 'D'):
                continue
            if not ligand_atom_tokens:
                continue
            chain_of.append(f[i_chain])
            is_prot.append(False)
    return np.array(chain_of), np.array(is_prot, dtype=bool)


def tokens_from_structure(path, ligand_atom_tokens=True):
    """Token table from either a PDB or an mmCIF file."""
    if path.lower().endswith('.cif'):
        return tokens_from_cif(path, ligand_atom_tokens)
    return tokens_from_pdb(path, ligand_atom_tokens)


def pruefe_ipsae(pae_npz, pdb, chain1='A', chain2='B', erwartet=None):
    """Check against a reference output. Returns the result dict."""
    z = np.load(pae_npz)
    pae = z[z.files[0]] if 'pae' not in z.files else z['pae']
    chain_of, is_prot = tokens_from_pdb(pdb)
    if len(chain_of) != pae.shape[0]:
        raise SystemExit(f"{len(chain_of)} tokens from the PDB, but the "
                         f"matrix is {pae.shape[0]} - the token order does "
                         f"not match")
    r = ipsae_pair(pae, chain_of, chain1, chain2, frame_valid=is_prot)
    print(f"  ipSAE {chain1}->{chain2} = {r['ipsae12']:.6f}  "
          f"(n0 {r['n0_12']}, d0 {r['d0_12']:.2f})")
    print(f"  ipSAE {chain2}->{chain1} = {r['ipsae21']:.6f}  "
          f"(n0 {r['n0_21']}, d0 {r['d0_21']:.2f})")
    print(f"  ipSAE (max)       = {r['ipsae']:.6f}")
    if erwartet:
        for k, v in erwartet.items():
            got = r[k]
            ok = abs(got - v) < 5e-4
            print(f"  {k}: {got:.6f} erwartet {v:.6f}  "
                  f"{'stimmt' if ok else 'WEICHT AB'}")
    return r


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print(__doc__)
        print("Aufruf: ipsae.py <pae.npz> <struktur.pdb> [Kette1 Kette2]")
        raise SystemExit(1)
    c1 = sys.argv[3] if len(sys.argv) > 3 else 'A'
    c2 = sys.argv[4] if len(sys.argv) > 4 else 'B'
    pruefe_ipsae(sys.argv[1], sys.argv[2], c1, c2)
