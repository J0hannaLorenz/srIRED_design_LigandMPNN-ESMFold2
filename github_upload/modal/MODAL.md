# Folding on modal.com

The folding step runs on modal.com's GPUs instead of a local card. Everything
else stays on your own computer: the sequence design, the consensus, the RMSD
and the ranked table.

## Once

```
pip install modal
modal token new
```

`modal token new` opens a browser and logs you in; the token is stored in
`~/.modal.toml`. You need a modal.com account first — it is free to create,
and new accounts come with a monthly credit. **Nobody but you can do this
step: the token belongs to your account.** Never put it into this folder or
into the repository.

## A dry run first - it submits nothing

```
python3 modal/fold_on_modal.py --folds 100
```

Plain python, not `modal run`: no job, no Volume, no token needed. It prints
how many sequences would be submitted, which GPU, how many structures, the
estimated GPU time, and where the results would land. Use it to check the
numbers before spending anything.

## The wild-type reference

The RMSD of every design is measured against the folded wild type, and that
reference has to exist before the designs are folded. It is **not** produced
here - it comes from whichever route you use for it - and the app stops with
an explanation if the file is missing.

The file in use is named by `ESM_WT_REFERENCE` in `config.sh`; by default
that is `esmfold/structures/WT_5OCM_homodimer_NDP_MePy_ESMFold2_.pdb`.

If you want the reference to come from 100 folds as well, which is the
cleaner choice because the designs are picked from 100:

1. fold the wild-type sequence 100 times on your route, as a dimer with two
   NDP and two MePy, each replicate with its own seed
2. put the structures in `esmfold/wt_replicates/`
3. `ESMFOLD2_REPLICATE_DIR=esmfold/wt_replicates bash 06c_consensus.sh`
4. point `ESM_WT_REFERENCE` at the structure that comes out

**One caveat worth knowing.** If the reference is folded on one service and
the designs on another, the difference between the two services sits inside
every RMSD value. The settings match (num_loops 3, num_sampling_steps 50,
dimer with NDP and MePy), but the model is not provably the same checkpoint:
the hosted API serves `esmfold2-fast-2026-05`, while this app loads
`biohub/ESMFold2-Fast` from Hugging Face. Folding the reference here as well
(`--with-wt`) avoids the question; it costs about 40 seconds of GPU time.

## Folding the designs

```
modal run modal/fold_on_modal.py --limit 5 --folds 5
```

Start with that - five sequences folded five times is a complete test of the
whole path. Then the real run:

```
modal run modal/fold_on_modal.py --folds 100
```

Each container folds one sequence 100 times, measures pLDDT and the RMSD
against the reference, picks the replicate that sits where the distribution
is densest, and sends back **that one structure** plus the table of all 100
value pairs. So about 1000 structures come down, not 100 000 - a few hundred
MB instead of 50 to 100 GB.

What arrives here:

| | |
|---|---|
| `esmfold/structures/<design>.cif` | the chosen structure per design |
| `work/replicate_values/<design>.tsv` | pLDDT, pTM, ipTM, RMSD and seed of all 100 replicates |
| `work/modal_picks.tsv` | per design: share in the densest crowd, number of crowds, distance to the second |

Then, on your own computer:

```
bash 06_esmfold_check.sh
bash 07_select.sh
```

Run the command again at any time: designs whose chosen structure is already
there are skipped, so an interrupted run simply continues.

## The settings

| flag | what it does | default |
|---|---|---|
| `--folds N` | how often each sequence is folded | 100 |
| `--limit N` | only the first N sequences (for testing) | 0 = all |
| `--sample-batch N` | diffusion samples per call; larger is faster but needs more GPU memory | 5 |
| `--precision` | fp8 or bf16 | fp8 |
| `--seed N` | base seed; the same value reproduces a run | 0 |
| `--recompute` | fold again even if the file is there | off |
| `--fasta`, `--out-dir` | other input or output paths | the workflow's own |

The GPU type and the model come from the environment:

```
MODAL_GPU=L40S modal run modal/fold_on_modal.py --folds 100
```

## What it costs

modal.com bills GPU time by the second. The run needs, per sequence, one
full pass through the model plus one cheap diffusion sample per extra
replicate. Taking 2 s for the pass and 0.35 s per sample:

| | structures | GPU time |
|---|---|---|
| 1000 x 1 | 1 000 | ~35 min |
| 1000 x 5 | 5 000 | ~1 h |
| 1000 x 100 | 100 000 | ~10 h |

Plus one to two minutes per container for loading the model, and the first
run's download of 26.5 GB into the Volume. Modal runs many containers at
once, so the wall-clock time is far shorter than the GPU time — but you pay
for the GPU time, not the wall-clock time. **What an hour costs depends on
the GPU type and your plan; look it up on modal.com before the big run, and
do the small test first.** The Volume keeps the weights, so you pay for that
download only once.

## What leaves your computer

The designed sequences and the wild-type sequence are sent to modal.com and
computed there. The structures come back to you. The BLAST report, the
conservation data and the ranked table never leave your machine.

If that is a problem for your group, use the local GPU path instead
(`06g_esmfold2_gpu.sh`) on an institute machine — the rest of the workflow is
identical.

## What is untested

**This file was written against Modal's documented API and has not been
run.** There is no Modal account and no GPU on the machine it was written on,
so neither the app nor the folding could be executed. The workflow's own
steps around it are tested; this one is not.

What to expect, and what to do:

- If a name in the Modal API has changed, the error appears immediately, on
  the first `modal run`, before any GPU time is used.
- `--limit 5 --folds 5` is the cheap way to find that out.
- The ESMFold2 calls inside `fold_one` are the same ones the local step uses,
  and those were checked against the installed `esm` 3.5.0.

Send the error message if something fails and it can be fixed.
