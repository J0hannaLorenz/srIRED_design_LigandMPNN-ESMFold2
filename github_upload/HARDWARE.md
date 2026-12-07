# Hardware, and what is needed to reach a remote GPU

## The shopping list

| | minimum | comfortable |
|---|---|---|
| GPU | NVIDIA, 20 GB VRAM | 24 GB or more |
| | RTX 3090, A5000, L4 | RTX 4090, L40S, A100, H100 |
| disk | 40 GB free | 60 GB |
| RAM | 16 GB | 32 GB |
| CPU | any x86_64 | 8 cores speeds up the sequence generation |
| OS | Linux x86_64 | |
| Python | 3.12 | |
| also | `git`, `curl`, ideally `conda` | |

Apple Silicon, AMD cards and Windows without WSL do not work: `triton` is
built for linux-x86_64 only, and fp8 needs CUDA.

Why 20 GB: the ESMFold2 weights occupy about 7 GB in fp8 or 13 GB in bf16,
and the activations for a 582-residue dimer with two ligands come on top.

## If the card is on another machine

Three things are needed, and nothing else:

1. **A way in.** SSH is enough:
   `ssh user@host`. On a cluster usually through a login node, with the
   actual job going to a compute node through SLURM or similar.
2. **A way to copy the folder across.**
   `scp -r 5ocm_workflow user@host:~/` or `rsync -av 5ocm_workflow user@host:~/`
   The package is 2 MB; the 27 GB of model weights are downloaded on the
   machine itself by `setup.sh`, not copied.
3. **Outbound network access on that machine**, for GitHub (LigandMPNN) and
   huggingface.co (the ESMFold2 weights). If the node has no internet, run
   `setup.sh` on the login node first so the weights land in the shared
   cache, or copy `~/.cache/huggingface` across manually.

That is all. Nothing needs to be installed on the sending side, no account
anywhere, no API key.

## On a cluster with a queue

`run.sh` runs in the foreground, so on a cluster it goes into a job script.
A SLURM example:

```
#!/bin/bash
#SBATCH --job-name=5ocm
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
cd ~/5ocm_workflow
bash run.sh --sequences 1000 --folds 5
```

If the job hits its time limit, start it again: finished sequences and
structures are skipped and only what is missing gets computed.

## What this package does not need

- no API key, no account, no hosted service
- no daily quota
- nothing is uploaded: the sequences stay on the machine
- no internet access while it runs, once `setup.sh` has finished
