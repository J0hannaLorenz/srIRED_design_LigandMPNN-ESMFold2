"""
Shared helper functions for the 5OCM design workflow.

No external dependencies apart from numpy (only for the distance maths).
Deliberately no Biopython or ProDy, so the scripts also run in a minimal
environment. Tested with Python 3.9 and newer.
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, field

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # common modified residues that are treated as protein
    "MSE": "M", "SEC": "U", "PYL": "O", "HYP": "P", "CSO": "C",
    "CME": "C", "KCX": "K", "MLY": "K", "SEP": "S", "TPO": "T",
    "PTR": "Y", "LLP": "K",
}

AA1TO3 = {v: k for k, v in list(AA3TO1.items())[:20]}

NON_POLYMER_SKIP = {"HOH", "DOD", "WAT"}

# ligand names used in the PDB for NADP(H)/NAD(H):
#   NAP = NADP+, NDP = NADPH, NAD = NAD+, NAI = NADH, NAX/NDO = Analoga
DEFAULT_LIGANDS = ("NAP", "NDP", "NAD", "NAI")


@dataclass
class Atom:
    name: str
    element: str
    x: float
    y: float
    z: float
    altloc: str = " "
    occupancy: float = 1.0

    @property
    def is_heavy(self) -> bool:
        return self.element != "H" and self.element != "D"


@dataclass
class Residue:
    resname: str
    resseq: int
    icode: str
    chain: str
    hetero: bool = False
    atoms: list = field(default_factory=list)

    @property
    def label(self) -> str:
        """PDB-Label wie LigandMPNN es erwartet, z.B. 'A170' oder 'A170B'."""
        return f"{self.chain}{self.resseq}{self.icode.strip()}"

    @property
    def one_letter(self) -> str:
        return AA3TO1.get(self.resname, "X")

    @property
    def key(self):
        return (self.resseq, self.icode)


@dataclass
class Structure:
    path: str
    protein: dict = field(default_factory=dict)   # chain -> [Residue] in PDB-Reihenfolge
    ligands: dict = field(default_factory=dict)   # chain -> [Residue] (HETATM, no water)
    seqres: dict = field(default_factory=dict)    # chain -> one-letter sequence from SEQRES

    def chain_sequence(self, chain: str) -> str:
        return "".join(r.one_letter for r in self.protein.get(chain, []))

    def residue_by_pdbnum(self, chain: str, resseq: int, icode: str = ""):
        icode = (icode or " ").ljust(1)
        for r in self.protein.get(chain, []):
            if r.resseq == resseq and r.icode.strip() == icode.strip():
                return r
        return None


def _element_from_atomname(name: str) -> str:
    name = name.strip()
    if not name:
        return "X"
    if name[0].isdigit():
        name = name[1:]
    return name[0].upper() if name else "X"


def parse_pdb(path: str, keep_altloc: str = "A") -> Structure:
    """Minimaler PDB-Parser.

    - takes the first MODEL only (NMR ensembles)
    - altloc: takes ' ' and whatever code keep_altloc names
    - protein = ATOM records plus HETATM of residues in AA3TO1 (e.g. MSE)
    - ligand = every other HETATM except water
    """
    st = Structure(path=path)
    seen = {}
    seqres = {}
    model_done = False

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                if model_done:
                    break
                continue
            if rec == "ENDMDL":
                model_done = True
                continue
            if rec == "SEQRES":
                chain = line[11]
                parts = line[19:].split()
                seqres.setdefault(chain, []).extend(parts)
                continue
            if rec not in ("ATOM  ", "HETATM"):
                continue

            resname = line[17:20].strip().upper()
            if resname in NON_POLYMER_SKIP:
                continue
            altloc = line[16]
            if altloc.strip() and altloc != keep_altloc:
                continue
            chain = line[21]
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26]
            atom_name = line[12:16]
            element = line[76:78].strip().upper() or _element_from_atomname(atom_name)
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0

            is_protein = resname in AA3TO1
            bucket = st.protein if is_protein else st.ligands
            rkey = (chain, resseq, icode, resname, is_protein)
            res = seen.get(rkey)
            if res is None:
                res = Residue(resname=resname, resseq=resseq, icode=icode,
                              chain=chain, hetero=(rec == "HETATM"))
                seen[rkey] = res
                bucket.setdefault(chain, []).append(res)
            res.atoms.append(Atom(atom_name.strip(), element, x, y, z, altloc, occ))

    for chain, names in seqres.items():
        st.seqres[chain] = "".join(AA3TO1.get(n.upper(), "X") for n in names)
    return st


# ---------------------------------------------------------------------------
# Alignment (Needleman-Wunsch, global, no affine gaps) - for the mapping
# ---------------------------------------------------------------------------

def nw_align(seq_a: str, seq_b: str, match: int = 2, mismatch: int = -1,
             gap: int = -2):
    """Global alignment. Returns a list of (i, j) with i/j as 0-based
    indices into seq_a/seq_b, and None for a gap."""
    n, m = len(seq_a), len(seq_b)
    # Score-Matrix
    score = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = score[i - 1][0] + gap
    for j in range(1, m + 1):
        score[0][j] = score[0][j - 1] + gap
    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        row, prev = score[i], score[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (match if ai == seq_b[j - 1] else mismatch)
            row[j] = max(diag, prev[j] + gap, row[j - 1] + gap)
    # Traceback
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            diag = score[i - 1][j - 1] + (
                match if seq_a[i - 1] == seq_b[j - 1] else mismatch)
            if score[i][j] == diag:
                pairs.append((i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and score[i][j] == score[i - 1][j] + gap:
            pairs.append((i - 1, None))
            i -= 1
            continue
        pairs.append((None, j - 1))
        j -= 1
    pairs.reverse()
    return pairs


# ---------------------------------------------------------------------------
# CSV-Helfer
# ---------------------------------------------------------------------------

def write_csv(path: str, fieldnames, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[ok] written: {path} ({len(rows)} rows)")


def read_csv(path: str):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_fasta(path: str):
    """Returns a list of (header, sequence)."""
    out, name, buf = [], None, []
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n\r")
            if line.startswith(">"):
                if name is not None:
                    out.append((name, "".join(buf)))
                name, buf = line[1:].strip(), []
            elif line.strip():
                buf.append(line.strip())
    if name is not None:
        out.append((name, "".join(buf)))
    return out


def write_fasta(path: str, records):
    with open(path, "w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
    print(f"[ok] written: {path} ({len(records)} sequences)")


def parse_position_list(text: str):
    """'D170, W178,S94' -> [('D', 170, ''), ('W', 178, ''), ('S', 94, '')]

    Accepted are 'D170', '170', 'A170' (a chain prefix is ignored when the
    token reads unambiguously as an amino acid - see --numbering) and
    Insertionscodes wie 'D170A'.
    """
    out = []
    for token in text.replace(";", ",").replace("\n", ",").split(","):
        tok = token.strip()
        if not tok:
            continue
        aa = ""
        rest = tok
        if rest[0].isalpha():
            aa = rest[0].upper()
            rest = rest[1:]
        num = ""
        while rest and rest[0].isdigit():
            num += rest[0]
            rest = rest[1:]
        if not num:
            raise SystemExit(f"could not read the position '{tok}'.")
        out.append((aa, int(num), rest.strip().upper()))
    return out


def shannon_entropy(counts: dict) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p, 2)
    return h


def eprint(*a):
    print(*a, file=sys.stderr)
