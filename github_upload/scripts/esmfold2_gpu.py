#!/usr/bin/env python3
"""ESMFold2 locally on an NVIDIA GPU - the folding step of this workflow.

Folds many sequences one after another on your own card, with no daily quota
and no queue. The output (mmCIF) is what 06_esmfold_check.sh and 07_select.sh
read, so the evaluation afterwards is unchanged.

This script requires a CUDA card and stops without one. That is a decision of
this script, not of the model: `esm` itself can also compute on the CPU (the
triton kernels are only accelerators and are skipped without CUDA). What
speaks against the CPU is memory and time - 13 GB in bf16 for the weights,
fp8 is not available without CUDA, and without the fused kernels one
structure takes orders of magnitude longer. If you want to try anyway:
--device cpu --esmc-precision bf16.

Once, on the GPU machine:
    bash scripts/gpu_setup.sh

Then:
    bash 06g_esmfold2_gpu.sh

Features:
  * **resume**: output files that already exist are skipped, so an
    interrupted run can simply be started again
  * **progress** with an estimate of the time left
  * the model is loaded **once** and used for every sequence
"""
import argparse
import json
import os
import time

COFACTOR_CCD = "NDP"              # NADPH; NAP = NADP+. NOT "NAD".
SUBSTRATE_SMILES = "CC1=NCCC1"     # 2-Methyl-1-pyrrolin
POCKET_CONTACTS = [94, 170, 174, 177, 178]   # sequence numbering 1..291


def read_fasta(path):
    out, name, buf = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            if name is not None:
                out.append((name, ''.join(buf)))
            name, buf = line[1:].split()[0], []
        elif line:
            buf.append(line)
    if name is not None:
        out.append((name, ''.join(buf)))
    return out


def build_input(seq, with_pocket, monomer, cofactor_ccd, substrate_smiles):
    """Six chains: protein A+B, cofactor C+D, substrate G+H."""
    from esm.models.esmfold2 import (LigandInput, PocketConditioning,
                                     ProteinInput, StructurePredictionInput)
    if monomer:
        return StructurePredictionInput(
            sequences=[ProteinInput(id=["A"], sequence=seq)])
    sequences = [
        ProteinInput(id=["A", "B"], sequence=seq),
        LigandInput(id=["C", "D"], ccd=[cofactor_ccd]),
        LigandInput(id=["G", "H"], smiles=substrate_smiles),
    ]
    pocket = None
    if with_pocket:
        # StructurePredictionInput has exactly ONE "pocket" field, so only one
        # of the two pockets can be specified, not both.
        pocket = PocketConditioning(binder_chain_id="G",
                                    contacts=[("A", i) for i in POCKET_CONTACTS])
    return StructurePredictionInput(sequences=sequences, pocket=pocket)


def save_pae(res, cif_path):
    """Write the PAE matrix of one result next to its structure.

    ipSAE is computed from the PAE between the two chains. The model returns
    the matrix, but it was previously discarded, and it cannot be recovered
    from the finished structure - so it has to be written here or not at all.

    float16 is deliberate: PAE comes in steps of 0.25 A, the rounding error is
    below 0.01 A, and the ipSAE value is unchanged to six decimals, while the
    file is less than half the size (about 0.8 MB per 690-token complex
    instead of 1.9 MB).

    Everything is wrapped in try/except: a long folding run must not die
    because a side file could not be written. On failure it returns the
    reason, which the caller records in confidence.json.
    """
    import numpy as np
    out = os.path.splitext(cif_path)[0] + '_pae.npz'
    try:
        pae = getattr(res, 'pae', None)
        if pae is None:
            return 'the result carries no pae field'
        pae = np.asarray(pae.detach().cpu().numpy() if hasattr(pae, 'detach')
                         else pae, dtype=np.float32)
        if pae.ndim == 3 and pae.shape[0] == 1:    # leading batch axis
            pae = pae[0]
        if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
            return f'unexpected pae shape {pae.shape}'

        extra = {}
        for field in ('residue_index', 'entity_id'):
            v = getattr(res, field, None)
            if v is None:
                continue
            v = v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
            extra[field] = np.asarray(v).reshape(-1)
        chains = getattr(getattr(res, 'complex', None), 'chain_id', None)
        if chains is not None:
            extra['chain_ids'] = np.array([str(c) for c in chains])

        np.savez_compressed(out, pae=pae.astype(np.float16), **extra)
        return None
    except Exception as exc:                       # noqa: BLE001
        try:
            if os.path.exists(out):
                os.remove(out)                     # no half-written file
        except OSError:
            pass
        return f'{type(exc).__name__}: {exc}'


def check_output(path):
    """Two protein chains, 2 x 48 and 2 x 6 ligand atoms?"""
    import collections
    prot, het = collections.Counter(), collections.Counter()
    cols, in_loop = {}, False
    for line in open(pfad):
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
        if g('group_PDB') == 'HETATM':
            het[(g('label_comp_id'), ch)] += 1
        elif g('label_atom_id').strip('"') == 'CA':
            prot[ch] += 1
    large = [k for k, v in het.items() if v >= 40]
    small = [k for k, v in het.items() if 0 < v < 40]
    ok = len(prot) == 2 and len(large) == 2 and len(small) == 2
    return ok, (f"{len(prot)} protein chains {dict(prot)} | "
                f"{len(large)} x large | {len(small)} x small")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fasta', required=True)
    ap.add_argument('--out-dir', default='esmfold/structures')
    ap.add_argument('--model', default='biohub/ESMFold2-Fast',
                    help='ESMFold2-Fast is faster; biohub/ESMFold2 is more accurate')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--esmc-precision', default='fp8',
                    help='fp8 (the default) halves the memory the weights '
                         'need and runs on any CUDA card - it is only faster '
                         'from compute capability 8.9 (Ada/Hopper) on. bf16 '
                         'needs about 13 GB instead of 7 GB.')
    ap.add_argument('--num-loops', type=int, default=3)
    ap.add_argument('--num-sampling-steps', type=int, default=50)
    ap.add_argument('--num-diffusion-samples', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0,
                    help='base seed. ESMFold2 is stochastic (its diffusion '
                         'head draws noise), so the same seed gives exactly '
                         'the same structure and a different seed gives a '
                         'different one.')
    ap.add_argument('--sample-batch-size', type=int, default=5,
                    help='how many diffusion samples to ask for in one call. '
                         'Larger is faster but needs more GPU memory; the '
                         'replicates of a sequence are produced in batches of '
                         'this size.')
    ap.add_argument('--folds', type=int, default=1,
                    help='how often to fold each sequence. More than 1 '
                         'writes <name>__rep001.cif, <name>__rep002.cif, '
                         'each with its own seed, for the consensus step.')
    ap.add_argument('--monomer', action='store_true')
    ap.add_argument('--no-pocket', action='store_true')
    ap.add_argument('--cofactor-ccd', default=COFACTOR_CCD)
    ap.add_argument('--substrate-smiles', default=SUBSTRATE_SMILES)
    ap.add_argument('--recompute', action='store_true',
                    help='fold structures again even if they already exist')
    ap.add_argument('--save-pae', action='store_true',
                    help='write the PAE matrix next to each structure as '
                         '<name>_pae.npz (float16, compressed - about 0.8 MB '
                         'for a 690-token complex). Needed for ipSAE. The '
                         'matrix cannot be recovered afterwards: without this '
                         'flag ipSAE can never be computed for these '
                         'structures unless they are folded again.')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    entries = [(n, s.split(':')[0]) for n, s in read_fasta(args.fasta)]
    folds = max(1, args.folds)

    def target(name, rep):
        """File name of one replicate. With --folds 1 the plain name."""
        return os.path.join(args.out_dir,
                            f"{name}.cif" if folds == 1 else f"{name}__rep{rep:03d}.cif")

    # One job per SEQUENCE, carrying the replicate numbers still missing.
    # The replicates of a sequence come from one pass through the model: the
    # expensive part (the language model and the folding trunk) runs once,
    # and num_diffusion_samples asks the diffusion head for several
    # structures from it. Folding each replicate separately would repeat
    # that expensive part every time.
    jobs = []
    for n, sq in entries:
        missing = [r for r in range(1, folds + 1)
                   if args.recompute or not os.path.exists(target(n, r))]
        if missing:
            jobs.append((n, sq, missing))
    total_jobs = len(entries) * folds
    open_count = sum(len(m) for _, _, m in jobs)
    todo = jobs
    print(f"{len(entries)} sequences in the file x {folds} fold(s) "
          f"= {total_jobs} structures, {open_count} still to compute"
          + (f", {total_jobs - open_count} already there" if open_count < total_jobs else ""))
    if folds > 1:
        print(f"the {folds} replicates of a sequence come from one pass through "
              f"the model,\nin batches of {args.sample_batch_size} diffusion samples")
    if not todo:
        print("Nothing to do.")
        return

    try:
        import torch
        from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model
    except ImportError as exc:
        raise SystemExit(f"[!] {exc}\n    Run this first:  bash scripts/gpu_setup.sh")

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit(
            "[!] No CUDA GPU found.\n"
            "    ESMFold2 needs an NVIDIA card with at least 20 GB of VRAM.\n"
            "    The sequences are already generated and stored in\n"
            "    work/designs_for_af2.fasta - copy this folder to a machine\n"
            "    with such a card and run 'bash run.sh' again there.")
    if args.device.startswith('cuda'):
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {name}, {vram:.1f} GB VRAM")
        if vram < 20:
            print("[!] Less than 20 GB of VRAM - this will probably be too tight.")

    print(f"loading the model: {args.model} ({args.esmc_precision}) ...", flush=True)
    t0 = time.time()
    model = EsmFold2Model.from_pretrained(
        args.model, device=args.device, esmc_precision=args.esmc_precision).eval()
    builder = ESMFold2InputBuilder()
    print(f"loaded in {time.time() - t0:.0f} s\n")

    report = {}
    json_path = os.path.join(args.out_dir, 'confidence.json')
    if os.path.exists(json_path):
        try:
            report = json.load(open(json_path))
        except Exception:
            report = {}

    start = time.time()
    errors = 0
    done = 0
    batch = max(1, args.sample_batch_size)
    for seq_i, (name, seq, missing) in enumerate(todo):
        spi = build_input(seq, not args.no_pocket, args.monomer,
                          args.cofactor_ccd, args.substrate_smiles)
        # split the missing replicates into batches of diffusion samples
        for b0 in range(0, len(missing), batch):
            want = missing[b0:b0 + batch]
            # one seed per batch, derived so that a repeated run reproduces it
            batch_seed = args.seed + seq_i * 1_000_003 + b0
            try:
                result = builder.fold(model, spi,
                                      num_loops=args.num_loops,
                                      num_sampling_steps=args.num_sampling_steps,
                                      num_diffusion_samples=len(want),
                                      seed=batch_seed)
                samples = result if isinstance(result, list) else [result]
            except Exception as exc:
                errors += len(want)
                for r in want:
                    key = name if folds == 1 else f"{name}__rep{r:03d}"
                    report[key] = {'error': f"{type(exc).__name__}: {exc}"}
                done += len(want)
                print(f"[{done}/{open_count}] ERROR {name:<26} "
                      f"{type(exc).__name__}: {exc}", flush=True)
                continue

            for r, res in zip(want, samples):
                p = target(name, r)
                with open(p, 'w') as fh:
                    fh.write(res.complex.to_mmcif())
                ok, finding = check_output(p)
                values = {'plddt': float(res.plddt.mean()), 'ptm': float(res.ptm)}
                if args.save_pae:
                    problem = save_pae(res, p)
                    values['pae_saved'] = (problem is None)
                    if problem:
                        values['pae_problem'] = problem
                if res.iptm is not None:
                    values['iptm'] = float(res.iptm)
                if res.pair_chains_iptm is not None:
                    values['pair_chains_iptm'] = [[float(x) for x in z]
                                                  for z in res.pair_chains_iptm.tolist()]
                    values['chain_ids'] = [str(c) for c in res.complex.chain_id]
                values['check'] = 'ok' if ok else finding
                values['seed'] = batch_seed
                report[os.path.splitext(os.path.basename(p))[0]] = values
                done += 1
                spent = time.time() - start
                per = spent / max(done, 1)
                left = per * (open_count - done)
                label = name if folds == 1 else f"{name} rep{r}"
                print(f"[{done}/{open_count}] {'ok ' if ok else '[!]'} {label:<30} "
                      f"{per:.1f} s/structure | about {left / 60:.0f} min left"
                      f" | pLDDT {values['plddt']:.3f}", flush=True)
            json.dump(report, open(json_path, 'w'), indent=2)

    json.dump(report, open(json_path, 'w'), indent=2)
    print(f"\nDone: {done - errors} structures in "
          f"{(time.time() - start) / 60:.1f} minutes"
          + (f", {errors} errors" if errors else ""))
    print(f"[ok] {json_path}")
    if folds > 1:
        print("Next:  bash 06c_consensus.sh, then 06_esmfold_check.sh and 07_select.sh")
    else:
        print("Next:  bash 06_esmfold_check.sh  and  bash 07_select.sh")


if __name__ == '__main__':
    main()
