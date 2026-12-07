"""
ESMFold2 folding on Modal for the SrIRED (5OCM) redesign workflow.

What this does
--------------
Folds one protein sequence as a homodimer with its cofactor and substrate:
    chains A, B  - two identical protein chains
    chains C, D  - two NADPH copies      (CCD code NDP)
    chains G, H  - two 2-methyl-1-pyrroline copies (SMILES CC1=NCCC1)

Each sequence is folded N times. Every replicate gets its own random seed, so
the replicates actually differ - ESMFold2's diffusion head draws noise, but with
a fixed seed every replicate would come out identical.

Replicate structures are written to a Modal Volume, not returned over the wire:
1000 sequences x 100 replicates is far too much data to move around. Only the
per-replicate scores come back, and the selection step later fetches just the
structures it needs.

Usage
-----
    # once, loads the model weights into the Volume (~26 GB, 20-40 min)
    modal run esmfold2_modal.py::prepare_weights

    # fold a FASTA file
    modal run esmfold2_modal.py --fasta designs.fasta --replicates 5

    # show what would be submitted, without submitting
    modal run esmfold2_modal.py --fasta designs.fasta --replicates 100 --dry-run

IMPORTANT - keep this identical to the reference run
----------------------------------------------------
The wild-type reference structure that all RMSD values are measured against was
produced on Biohub. MODEL_ID, NUM_LOOPS and NUM_SAMPLING_STEPS below must match
the values that reference was made with, otherwise the RMSD you measure is a
difference between two methods rather than a difference between designs. That is
exactly the error that made the Boltz reference unusable.
"""

import json
import os

import modal

# ---------------------------------------------------------------- settings ---

APP_NAME = "esmfold2-srired"

# Must match the model used for the wild-type reference on Biohub.
MODEL_ID = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")

# Must match the reference run as well. Confirm these against the Biohub
# settings before the large run.
NUM_LOOPS = int(os.environ.get("ESMFOLD2_NUM_LOOPS", "20"))
NUM_SAMPLING_STEPS = int(os.environ.get("ESMFOLD2_NUM_SAMPLING_STEPS", "100"))

# A10 has 24 GB, which is enough and is the cheapest card that fits.
GPU_TYPE = os.environ.get("MODAL_GPU", "A10")

# Starter plan allows 10 concurrent GPU containers.
MAX_CONTAINERS = int(os.environ.get("MODAL_CONCURRENCY", "10"))

# Ligands. NDP is NADPH (reduced) - not NAP, which is NADP+ and carries no
# hydride to transfer.
COFACTOR_CCD = "NDP"
SUBSTRATE_SMILES = "CC1=NCCC1"
PROTEIN_CHAINS = ["A", "B"]
COFACTOR_CHAINS = ["C", "D"]
SUBSTRATE_CHAINS = ["G", "H"]

WEIGHTS_DIR = "/weights"
OUTPUT_DIR = "/output"

weights = modal.Volume.from_name("esmfold2-weights", create_if_missing=True)
output = modal.Volume.from_name("esmfold2-output", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("esm==3.5.0", "numpy")
    .env(
        {
            "HF_HOME": WEIGHTS_DIR,
            "TORCH_HOME": WEIGHTS_DIR,
            "ESM_CACHE_DIR": WEIGHTS_DIR,
        }
    )
)

app = modal.App(APP_NAME, image=image)


# ------------------------------------------------------- one-time weights ---


@app.function(volumes={WEIGHTS_DIR: weights}, timeout=60 * 60 * 2)
def prepare_weights() -> dict:
    """Download the model weights and the chemical component dictionary once."""
    import subprocess
    import time

    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model

    started = time.time()
    EsmFold2Model.from_pretrained(MODEL_ID, device="cpu")
    # Pulls ccd.pkl (~400 MB), which holds the ligand definitions such as NDP.
    ESMFold2InputBuilder()
    weights.commit()

    size = subprocess.run(
        ["du", "-sh", WEIGHTS_DIR], capture_output=True, text=True
    ).stdout.strip()
    return {
        "model": MODEL_ID,
        "seconds": round(time.time() - started, 1),
        "size": size,
    }


# ------------------------------------------------------------- the folding ---


@app.function(
    gpu=GPU_TYPE,
    volumes={WEIGHTS_DIR: weights, OUTPUT_DIR: output},
    timeout=60 * 60,
    max_containers=MAX_CONTAINERS,
)
def fold_sequence(job: dict) -> dict:
    """Fold one sequence `replicates` times. Returns scores, not structures."""
    import time
    from pathlib import Path

    import torch
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    sequence_id = job["id"]
    sequence = job["sequence"].split(":")[0].replace("*", "").upper()
    replicates = int(job["replicates"])
    base_seed = int(job["seed"])

    if not sequence or any(aa not in "ACDEFGHIKLMNPQRSTVWY" for aa in sequence):
        raise ValueError(f"{sequence_id}: empty or unsupported sequence")

    out_dir = Path(OUTPUT_DIR) / sequence_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = EsmFold2Model.from_pretrained(MODEL_ID, device="cuda").eval()
    builder = ESMFold2InputBuilder()

    structure_input = StructurePredictionInput(
        sequences=[
            ProteinInput(id=PROTEIN_CHAINS, sequence=sequence),
            LigandInput(id=COFACTOR_CHAINS, ccd=[COFACTOR_CCD]),
            LigandInput(id=SUBSTRATE_CHAINS, smiles=SUBSTRATE_SMILES),
        ]
    )
    features, chain_infos = builder.prepare_input(
        structure_input, seed=base_seed, device=model.device
    )

    rows = []
    started = time.time()
    for replicate in range(1, replicates + 1):
        # Each replicate needs its own seed, or all of them come out identical.
        seed = base_seed + replicate
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                raw = model(
                    **features,
                    num_loops=NUM_LOOPS,
                    num_sampling_steps=NUM_SAMPLING_STEPS,
                    num_diffusion_samples=1,
                )
        result = builder.decode(
            raw, features, chain_infos, num_diffusion_samples=1,
            complex_id=sequence_id,
        )[0]

        name = f"{sequence_id}__rep{replicate:03d}.cif"
        (out_dir / name).write_text(result.complex.to_mmcif())

        plddt = result.complex.plddt
        rows.append(
            {
                "sequence_id": sequence_id,
                "replicate": replicate,
                "seed": seed,
                "file": f"{sequence_id}/{name}",
                "plddt_mean": float(sum(plddt) / len(plddt)),
                "ptm": float(result.ptm) if result.ptm is not None else None,
                "iptm": float(result.iptm) if result.iptm is not None else None,
            }
        )

    (out_dir / "scores.json").write_text(json.dumps(rows, indent=2))
    output.commit()

    elapsed = time.time() - started
    return {
        "sequence_id": sequence_id,
        "replicates": replicates,
        "seconds_total": round(elapsed, 1),
        "seconds_per_fold": round(elapsed / replicates, 2),
        "scores": rows,
    }


# ------------------------------------------------------------- entry point ---

# Per-second price of the GPU, for the cost preview only. From modal.com/pricing
PRICE_PER_SECOND = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
}


def _read_fasta(path):
    records, name, chunks = [], None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name, chunks = line[1:].split()[0], []
        else:
            chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


@app.local_entrypoint()
def main(
    fasta: str,
    replicates: int = 1,
    seed: int = 20261206,
    scores_out: str = "modal_scores.json",
    dry_run: bool = False,
):
    records = _read_fasta(fasta)
    total = len(records) * replicates
    price = PRICE_PER_SECOND.get(GPU_TYPE, 0.000275)

    print(f"model            {MODEL_ID}")
    print(f"num_loops        {NUM_LOOPS}")
    print(f"sampling steps   {NUM_SAMPLING_STEPS}")
    print(f"gpu              {GPU_TYPE}, up to {MAX_CONTAINERS} in parallel")
    print(f"sequences        {len(records)}")
    print(f"replicates each  {replicates}")
    print(f"structures       {total}")
    for seconds in (2, 5):
        cost = total * seconds * price
        hours = total * seconds / 3600
        wall = hours / MAX_CONTAINERS
        print(
            f"  at {seconds} s/fold: {hours:.1f} GPU-hours, "
            f"about ${cost:.2f}, roughly {wall:.1f} h of waiting"
        )

    if dry_run:
        print("\ndry run - nothing was submitted")
        return

    jobs = [
        {"id": name, "sequence": seq, "replicates": replicates,
         "seed": seed + 1_000_003 * i}
        for i, (name, seq) in enumerate(records, start=1)
    ]

    all_rows, timings = [], []
    for res in fold_sequence.map(jobs):
        all_rows.extend(res["scores"])
        timings.append(res["seconds_per_fold"])
        print(f"{res['sequence_id']}: {res['replicates']} folds, "
              f"{res['seconds_per_fold']} s per fold")

    with open(scores_out, "w") as handle:
        json.dump(all_rows, handle, indent=2)

    if timings:
        measured = sum(timings) / len(timings)
        print(f"\nmeasured {measured:.2f} s per fold")
        print(f"1000 x 100 folds would be "
              f"{100_000 * measured / 3600:.0f} GPU-hours, "
              f"about ${100_000 * measured * price:.0f}")
    print(f"scores written to {scores_out}")
    print(f"structures are in the Modal volume 'esmfold2-output'")
