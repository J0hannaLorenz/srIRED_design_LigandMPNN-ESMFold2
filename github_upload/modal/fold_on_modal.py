#!/usr/bin/env python3
"""Fold the designs with ESMFold2 on modal.com, and pick one structure each.

Why the picking happens up there and not here: 1000 designs x 100 replicates
is 100 000 structures, which is 50 to 100 GB. Downloading all of that to
judge it locally would take longer than the folding. So each container folds
one sequence 100 times, measures pLDDT and the Ca-RMSD against the folded
wild type, picks the one replicate that sits where the distribution is
densest, and sends back **that one structure** plus the table of all 100
value pairs. What arrives here is about 1000 structures and one small table.

Only the designs are folded here. The wild-type reference is produced on
another route and has to exist before this runs - the script stops with an
explanation if it does not. It is still picked by the same rule as the
designs, because a reference has to be produced the same way as the thing
measured against it, or the comparison is between two different kinds of
object. See MODAL.md, 'The wild-type reference'.

Nothing else in the workflow changes: the chosen structures land in
esmfold/structures/ and steps 06 and 07 read them as before.

Usage, from the 5ocm_workflow folder:

    pip install modal                        # once
    modal token set ... / modal profile activate ...   # once, your own token
    modal run modal/fold_on_modal.py --limit 5 --folds 5     # small test
    modal run modal/fold_on_modal.py --folds 100             # the real run

See MODAL.md. The sequences leave your computer and are computed on
modal.com; the structures come back.
"""
import json
import math
import os
import pathlib

import modal

# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------
APP_NAME = "ired-esmfold2"
MODEL = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
CCD_REPO = "biohub/ESMFold2"           # ccd.pkl lives here, not in -Fast
GPU = os.environ.get("MODAL_GPU", "A10G")
CONCURRENCY = int(os.environ.get("MODAL_CONCURRENCY", "10"))
PRECISION = os.environ.get("ESMFOLD2_PRECISION", "fp8")

# the ligands, exactly as in the local step
COFACTOR_CCD = "NDP"                   # NADPH, the reduced form that carries the hydride
SUBSTRATE_SMILES = "CC1=NCCC1"         # 2-methyl-1-pyrroline
POCKET_CONTACTS = [94, 170, 174, 177, 178]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("esm", "huggingface_hub", "numpy")
)
weights = modal.Volume.from_name("esmfold2-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"

app = modal.App(APP_NAME)


# --------------------------------------------------------------------------
# the parts that run on modal.com
# --------------------------------------------------------------------------
@app.function(image=image, volumes={WEIGHTS_DIR: weights}, timeout=60 * 60 * 6)
def download_weights():
    """Puts the model weights and the CCD dictionary into the Volume.

    ccd.pkl is fetched explicitly: it lives in biohub/ESMFold2 while the
    model here is biohub/ESMFold2-Fast, so the model snapshot does not
    include it, and without it the first fold fails.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ["HF_HOME"] = WEIGHTS_DIR
    print(f"downloading {MODEL} ...", flush=True)
    path = snapshot_download(MODEL, cache_dir=WEIGHTS_DIR)
    print("model in:", path)
    print("downloading ccd.pkl ...", flush=True)
    ccd = hf_hub_download(repo_id=CCD_REPO, filename="ccd.pkl", cache_dir=WEIGHTS_DIR)
    print("CCD dictionary in:", ccd)
    weights.commit()
    return {"model": path, "ccd": ccd}


def _median(xs):
    ys = sorted(xs)
    n = len(ys)
    return float('nan') if n == 0 else (
        ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2]))


def _density_pick(rows):
    """The same arithmetic as scripts/density_pick.py, inlined.

    This file runs on modal.com, where scripts/ is not present, so the
    function cannot be imported. If one is changed, change the other.
    """
    usable = [i for i, r in enumerate(rows)
              if all(v is not None and v == v for v in r)]
    if not usable:
        return {'index': None, 'share': '', 'n_modes': '', 'second_at': '',
                'bandwidth': ''}
    if len(usable) == 1:
        return {'index': usable[0], 'share': 1.0, 'n_modes': 1,
                'second_at': '', 'bandwidth': ''}
    dims = len(rows[usable[0]])
    meds = [_median([rows[i][d] for i in usable]) for d in range(dims)]
    scales = []
    for d in range(dims):
        mad = _median([abs(rows[i][d] - meds[d]) for i in usable]) * 1.4826
        scales.append(mad if mad > 1e-9 else 1.0)
    z = [[(rows[i][d] - meds[d]) / scales[d] for d in range(dims)] for i in usable]
    n = len(usable)
    h = max(0.25, n ** (-1.0 / (dims + 4)))

    def dist(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    scores = [sum(math.exp(-dist(a, b) ** 2 / (2 * h * h)) for b in z) for a in z]
    best = max(range(n), key=lambda i: scores[i])

    def shift(point, rounds=40):
        cur = list(point)
        for _ in range(rounds):
            num, den = [0.0] * dims, 0.0
            for b in z:
                w = math.exp(-dist(cur, b) ** 2 / (2 * h * h))
                den += w
                for d in range(dims):
                    num[d] += w * b[d]
            if den == 0:
                break
            nxt = [num[d] / den for d in range(dims)]
            if dist(cur, nxt) < 1e-4:
                return nxt
            cur = nxt
        return cur

    peaks = [shift(p) for p in z]
    modes = []
    for i, pk in enumerate(peaks):
        for m in modes:
            if dist(pk, m[0]) <= h:
                m[1].append(i)
                break
        else:
            modes.append((pk, [i]))
    own = next((m for m in modes if best in m[1]), modes[0])
    share = len(own[1]) / n
    rest = [i for i in range(n) if i not in own[1]]
    floor = max(2, int(round(0.05 * n)))
    n_modes, second_at = 1, ''
    if len(rest) >= floor:
        n_modes = 2
        centre = [sum(z[i][d] for i in rest) / len(rest) for d in range(dims)]
        mine = [sum(z[i][d] for i in own[1]) / len(own[1]) for d in range(dims)]
        second_at = round(dist(mine, centre) / h, 2)
    return {'index': usable[best], 'share': round(share, 3),
            'n_modes': n_modes, 'second_at': second_at,
            'bandwidth': round(h, 3)}


def _build_input(seq, monomer=False, with_pocket=True):
    """Six chains: protein A+B, cofactor C+D, substrate G+H."""
    from esm.models.esmfold2 import (LigandInput, PocketConditioning,
                                     ProteinInput, StructurePredictionInput)
    if monomer:
        return StructurePredictionInput(
            sequences=[ProteinInput(id=["A"], sequence=seq)])
    sequences = [
        ProteinInput(id=["A", "B"], sequence=seq),
        LigandInput(id=["C", "D"], ccd=[COFACTOR_CCD]),
        LigandInput(id=["G", "H"], smiles=SUBSTRATE_SMILES),
    ]
    pocket = None
    if with_pocket:
        pocket = PocketConditioning(binder_chain_id="G",
                                    contacts=[("A", i) for i in POCKET_CONTACTS])
    return StructurePredictionInput(sequences=sequences, pocket=pocket)


def _ca_of_first_chain(cif_text):
    """{residue number: (x, y, z)} of the first protein chain, from mmCIF."""
    cols, in_loop, ca = {}, False, {}
    first = None
    for line in cif_text.splitlines():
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
        if g('group_PDB') != 'ATOM' or g('label_atom_id').strip('"') != 'CA':
            continue
        ch = g('auth_asym_id') if g('auth_asym_id') != '.' else g('label_asym_id')
        if first is None:
            first = ch
        if ch != first:
            continue
        try:
            ca[int(g('auth_seq_id'))] = (float(g('Cartn_x')), float(g('Cartn_y')),
                                         float(g('Cartn_z')))
        except ValueError:
            pass
    return ca


def _ca_of_first_chain_pdb(pdb_text):
    ca, first = {}, None
    for line in pdb_text.splitlines():
        if not line.startswith('ATOM') or line[12:16].strip() != 'CA':
            continue
        ch = line[21]
        if first is None:
            first = ch
        if ch != first:
            continue
        ca[int(line[22:26])] = (float(line[30:38]), float(line[38:46]),
                                float(line[46:54]))
    return ca


def _rmsd(a, b):
    """Ca-RMSD after optimal superposition, over the shared residue numbers."""
    import numpy as np
    shared = sorted(set(a) & set(b))
    if len(shared) < 50:
        return float('nan')
    P = np.array([a[i] for i in shared], dtype=float)
    Q = np.array([b[i] for i in shared], dtype=float)
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))


@app.function(image=image, gpu=GPU, volumes={WEIGHTS_DIR: weights},
              timeout=60 * 60 * 3, retries=1,
              max_containers=CONCURRENCY)
def fold_and_pick(job):
    """Folds one sequence N times and returns the chosen structure only.

    job = {"name", "seq", "folds", "seed", "sample_batch",
           "reference_ca" (optional), "num_loops", "num_sampling_steps"}

    Returns {"name", "cif" (the chosen replicate), "chosen_rep",
             "values" (one row per replicate), "pick" (share, modes, ...),
             "errors"}.
    """
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model

    os.environ["HF_HOME"] = WEIGHTS_DIR
    name, seq = job["name"], job["seq"]
    folds = max(1, int(job.get("folds", 1)))
    batch = max(1, int(job.get("sample_batch", 5)))
    seed0 = int(job.get("seed", 0))
    ref_ca = {int(k): tuple(v) for k, v in (job.get("reference_ca") or {}).items()}

    model = EsmFold2Model.from_pretrained(
        MODEL, device="cuda", esmc_precision=job.get("precision", PRECISION)).eval()
    builder = ESMFold2InputBuilder()
    spi = _build_input(seq, monomer=job.get("monomer", False),
                       with_pocket=job.get("pocket", True))

    cifs, values, errors = [], [], []
    done = 0
    while done < folds:
        want = min(batch, folds - done)
        seed = seed0 + done
        try:
            result = builder.fold(
                model, spi,
                num_loops=int(job.get("num_loops", 3)),
                num_sampling_steps=int(job.get("num_sampling_steps", 50)),
                num_diffusion_samples=want,
                seed=seed)
            samples = result if isinstance(result, list) else [result]
            for k, res in enumerate(samples):
                cif = res.complex.to_mmcif()
                cifs.append(cif)
                row = {"rep": done + k + 1, "seed": seed,
                       "plddt": float(res.plddt.mean()),
                       "ptm": float(res.ptm)}
                if res.iptm is not None:
                    row["iptm"] = float(res.iptm)
                row["rmsd_wt"] = (_rmsd(_ca_of_first_chain(cif), ref_ca)
                                  if ref_ca else float('nan'))
                values.append(row)
        except Exception as exc:                        # noqa: BLE001
            errors.append({"rep_from": done + 1, "rep_to": done + want,
                           "error": f"{type(exc).__name__}: {exc}"})
        done += want

    del model
    torch.cuda.empty_cache()

    if not values:
        return {"name": name, "cif": None, "values": [], "errors": errors,
                "pick": {}}

    # pLDDT and RMSD decide, nothing else. Without a reference (the wild-type
    # phase) the RMSD column is unknown and only pLDDT is used.
    rows = [[v["plddt"], v.get("rmsd_wt", float('nan'))] for v in values]
    if all(r[1] != r[1] for r in rows):
        rows = [[v["plddt"]] for v in values]
    pick = _density_pick(rows)
    i = pick["index"] if pick["index"] is not None else 0
    return {"name": name, "cif": cifs[i], "chosen_rep": values[i]["rep"],
            "values": values, "pick": pick, "errors": errors}


# --------------------------------------------------------------------------
# the part that runs on your own computer
# --------------------------------------------------------------------------
# The input is work/designs_for_af2.fasta, which step 05 always writes. The
# single-chain file work/designs_chainA.fasta is produced by the local GPU
# step only, so depending on it would break the Modal route on a machine
# without a card. The chain separator is cut below.
def _read_fasta(path):
    out, name, buf = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(buf)))
            name, buf = line[1:].split()[0], []
        elif line:
            buf.append(line)
    if name is not None:
        out.append((name, "".join(buf)))
    return out


@app.local_entrypoint()
def main(fasta: str = "work/designs_for_af2.fasta",
         out_dir: str = "esmfold/structures",
         values_dir: str = "work/replicate_values",
         reference: str = "esmfold/structures/WT_5OCM_homodimer_NDP_MePy_ESMFold2_.pdb",
         folds: int = 100,
         limit: int = 0,
         seed: int = 0,
         sample_batch: int = 5,
         num_loops: int = 3,
         num_sampling_steps: int = 50,
         recompute: bool = False,
         with_wt: bool = False):
    """Folds the designs. The wild-type reference is NOT folded here.

    The reference is made separately - see MODAL.md - and only the designs
    go to modal.com. With --with-wt the wild type is folded here as well,
    which is off by default on purpose.
    """
    root = pathlib.Path(__file__).resolve().parent.parent
    p = lambda s: (root / s) if not os.path.isabs(s) else pathlib.Path(s)
    fasta_path, out_path, values_path, ref_path = (p(fasta), p(out_dir),
                                                   p(values_dir), p(reference))
    out_path.mkdir(parents=True, exist_ok=True)
    values_path.mkdir(parents=True, exist_ok=True)

    if not fasta_path.exists():
        raise SystemExit(f"[!] {fasta_path} is missing - run 05_postprocess.sh first")

    entries = [(n, s.split(":")[0]) for n, s in _read_fasta(str(fasta_path))]
    wt = [(n, s) for n, s in entries if "wt" in n.lower()]
    designs = [(n, s) for n, s in entries if "wt" not in n.lower()]
    if limit:
        designs = designs[:limit]

    print(f"GPU {GPU} | model {MODEL} | {PRECISION} | up to {CONCURRENCY} at once")
    print(f"{len(designs)} designs + {len(wt)} wild type, {folds} folds each")
    print("making sure the weights are in the Volume ...", flush=True)
    download_weights.remote()

    def store(res):
        """Writes the chosen structure and the table of all replicates."""
        name = res["name"]
        if res["cif"]:
            (out_path / f"{name}.cif").write_text(res["cif"])
        rows = res["values"]
        if rows:
            keys = ["rep", "seed", "plddt", "ptm", "iptm", "rmsd_wt"]
            with open(values_path / f"{name}.tsv", "w") as fh:
                fh.write("\t".join(keys) + "\n")
                for r in rows:
                    fh.write("\t".join(str(r.get(k, "")) for k in keys) + "\n")
        for e in res["errors"]:
            print(f"[!] {name} rep {e['rep_from']}-{e['rep_to']}: {e['error']}")
        pk = res.get("pick") or {}
        print(f"  {name}: chose rep {res.get('chosen_rep')} of {len(rows)} | "
              f"share {pk.get('share')} | modes {pk.get('n_modes')}", flush=True)
        return pk

    # ---- the wild-type reference ----
    # It is not folded here unless asked: she makes it on another route, and
    # only the designs go to modal.com.
    picks = {}
    if not ref_path.exists() and not with_wt:
        raise SystemExit(
            f"[!] the RMSD reference is missing:\n    {ref_path}\n\n"
            "    The wild type is folded separately, not here. Make the\n"
            "    reference first (see MODAL.md, 'The wild-type reference'):\n"
            "      - fold the wild-type sequence 100 times on whichever route\n"
            "        you use, as a dimer with two NDP and two MePy\n"
            "      - put the 100 structures in esmfold/wt_replicates/\n"
            "      - bash 06c_consensus.sh --wt   (picks the representative)\n\n"
            "    Or, to fold it here after all:  --with-wt")
    if wt and with_wt and (recompute or not ref_path.exists()):
        print(f"\n=== the wild type, {folds} folds (--with-wt) ===")
        wt_name, wt_seq = wt[0]
        res = fold_and_pick.remote({
            "name": "WT_reference", "seq": wt_seq, "folds": folds,
            "seed": seed, "sample_batch": sample_batch,
            "num_loops": num_loops, "num_sampling_steps": num_sampling_steps})
        if not res["cif"]:
            raise SystemExit("[!] the wild type could not be folded - see the errors above")
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(res["cif"])
        picks["WT_reference"] = store(res)
        print(f"[ok] reference written: {ref_path}")
        print("    Set ESM_WT_REFERENCE in config.sh to this file.")
    elif ref_path.exists():
        print(f"\nreference already there: {ref_path.name}")


    # the reference's Ca trace travels with every job
    ref_text = ref_path.read_text() if ref_path.exists() else ""
    ref_ca = (_ca_of_first_chain(ref_text) if ref_path.suffix == ".cif"
              else _ca_of_first_chain_pdb(ref_text)) if ref_text else {}
    if not ref_ca:
        print("[i] no reference: the RMSD column stays empty and the pick "
              "uses pLDDT alone.")

    # ---- phase 2: the designs ----
    jobs = []
    for i, (name, seq) in enumerate(designs):
        if not recompute and (out_path / f"{name}.cif").exists():
            continue
        jobs.append({"name": name, "seq": seq, "folds": folds,
                     "seed": seed + (i + 1) * 1_000_003,
                     "sample_batch": sample_batch,
                     "num_loops": num_loops,
                     "num_sampling_steps": num_sampling_steps,
                     "reference_ca": {str(k): list(v) for k, v in ref_ca.items()}})
    print(f"\n=== {len(jobs)} designs to fold "
          f"({len(designs) - len(jobs)} already here) ===")
    if not jobs:
        print("Nothing to do.")
    for res in fold_and_pick.map(jobs, order_outputs=False):
        picks[res["name"]] = store(res)

    # one summary table of the picks
    if picks:
        with open(values_path.parent / "modal_picks.tsv", "w") as fh:
            fh.write("name\tcluster_share\tn_modes\tsecond_mode_at\tbandwidth\n")
            for name, pk in sorted(picks.items()):
                fh.write(f"{name}\t{pk.get('share','')}\t{pk.get('n_modes','')}\t"
                         f"{pk.get('second_at','')}\t{pk.get('bandwidth','')}\n")
        print(f"\n[ok] {values_path.parent / 'modal_picks.tsv'}")

    print(f"[ok] chosen structures in {out_path}")
    print(f"[ok] all replicate values in {values_path}")
    print("\nNext, on your own computer:")
    print("  bash 06_esmfold_check.sh")
    print("  bash 07_select.sh")


# --------------------------------------------------------------------------
# a dry run: what WOULD be submitted. Submits nothing, costs nothing, and
# needs no token - plain python, not "modal run":
#
#     python modal/fold_on_modal.py --folds 100
#
def _dry_run(fasta="work/designs_for_af2.fasta",
             reference="esmfold/structures/WT_5OCM_homodimer_NDP_MePy_ESMFold2_.pdb",
             out_dir="esmfold/structures", folds=100, limit=0,
             sample_batch=5, trunk_s=2.0, sample_s=0.35):
    root = pathlib.Path(__file__).resolve().parent.parent
    p = lambda s: (root / s) if not os.path.isabs(s) else pathlib.Path(s)
    fasta_path, ref_path, out_path = p(fasta), p(reference), p(out_dir)

    print("=== dry run: nothing is submitted ===\n")
    print(f"input FASTA      : {fasta_path}"
          f"{'' if fasta_path.exists() else '   [!] MISSING'}")
    if not fasta_path.exists():
        print("\nRun 05_postprocess.sh first; it writes that file.")
        return
    entries = [(n, s.split(':')[0]) for n, s in _read_fasta(str(fasta_path))]
    wt = [e for e in entries if 'wt' in e[0].lower()]
    designs = [e for e in entries if 'wt' not in e[0].lower()]
    if limit:
        designs = designs[:limit]
    have = sum(1 for n, _ in designs if (out_path / f"{n}.cif").exists())

    print(f"sequences        : {len(designs)} designs, {len(wt)} wild type")
    print(f"already folded   : {have} (those are skipped)")
    print(f"folds per design : {folds}, in batches of {sample_batch} diffusion samples")
    print(f"structures to make: {(len(designs) - have + len(wt)) * folds}")
    print()
    print(f"GPU              : {GPU}")
    print(f"at once          : up to {CONCURRENCY} containers")
    print(f"precision        : {PRECISION}")
    print(f"model            : {MODEL}")
    print(f"Volume           : esmfold2-weights  (26.5 GB on the first run)")
    print()
    print(f"reference        : {ref_path.name}"
          f"{'  (there)' if ref_path.exists() else '  -> phase 1 would create it'}")
    print(f"chosen structures: {out_path}")
    print(f"replicate values : {p('work/replicate_values')}")
    print()
    jobs = len(designs) - have + (0 if ref_path.exists() else len(wt))
    gpu_s = jobs * (trunk_s + max(0, folds - 1) * sample_s)
    print(f"jobs to submit   : {jobs}")
    print(f"GPU time         : {gpu_s / 3600:.1f} h "
          f"({trunk_s} s per pass + {sample_s} s per extra sample, estimated)")
    print(f"wall clock       : about {gpu_s / 3600 / max(1, CONCURRENCY):.1f} h "
          f"at {CONCURRENCY} containers, plus 1-2 min each for loading the model")
    print()
    print("What it costs depends on the GPU type and your plan - look it up on")
    print("modal.com. Nothing here has been submitted.")
    print("\nTo run it for real:")
    print(f"  modal run modal/fold_on_modal.py --folds {folds}"
          + (f" --limit {limit}" if limit else ""))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Dry run: show what a fold on modal.com would submit.")
    ap.add_argument("--fasta", default="work/designs_for_af2.fasta")
    ap.add_argument("--folds", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-batch", type=int, default=5)
    _dry_run(**{k.replace('-', '_'): v for k, v in vars(ap.parse_args()).items()})
