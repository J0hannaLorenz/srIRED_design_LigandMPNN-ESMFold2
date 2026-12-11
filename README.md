# srIRED_design_LigandMPNN-ESMFold2
Computational design of srIRED sequence variants using LigandMPNN. Designed sequences are evaluated with ESMFold2 and compared with the naturally occurring IRED structure. Followed by analyzing their catalytic activity and potential evolutionary optimization, proving new perspectives beyond conventional IRED engineering.

Protocol to redesign enzyme sequences with LigandMPNN followed in Dauparas et. al. 2024 (https://github.com/dauparas/LigandMPNN?tab=MIT-1-ov-file) and Krasnow et. al.2025 (https://github.com/Nicholas-Krasnow/sequence-design-guide)
# OO_setup
To generate IRED variants with amino acid modifications in the wild type (WT) sequence, the LigandMPNN surface needs to be downloaded, and a connection to Python 3 must be established. The code will be executed in the terminal, with the exception of the protein structure prediction step using ESMFold2, which will be used to evaluate the generated sequences. For the ESMFold2 step we used modal (https://modal.com/)
## Files you have to supply

This repository contains the code only. Structures, sequences and results are
not included. Four things have to be in place before the first run.

**1. The design template** — newly designed sequences will be based on this structure: the
homodimer with NADPH and the substrate bound, as a homodimer (chains A and B), residues 1 to 291.
Deposit in `input/` and enter its path in `config.sh` under `PDB_CLEAN` and
`DISTANCE_STRUCTURE`. Without it `run.sh` stops at once with
`design structure missing`.

**2. The folded wild type** — the reference all metrics are measured against in
steps 6 and 7: RMSD, the hydride distance and the N10 criterion. Deposit in
`esmfold/structures/`; the file name must contain `WT`, that is how it will be identified. If you skip this step, the pipeline folds its own structure, which is the cleaner
comparison anyway, because wild type and designs then come from the same run.

**3. `work/conservation.csv`** — conservation per position, used by step 3 to
keep conserved positions fixed. Needed as long as `FIX_CONSERVED="yes"`.

**4. The sequence alignment** — only needed if you want to recompute the
conservation yourself. Set it in `config.sh` under `CONSERVATION_MSA`.

Everything else in `work/` is produced by steps 1 to 3, so you do not need to
bring it. Run `setup.sh` first, it checks all of this and names what is missing.

Two things about the template can cause silent errors. The residue numbering
must match: the catalytic residues have to be `D170`, `W178` and `S94` in your
file, otherwise the fixed positions point at the wrong residues. And the cofactor should be NADPH (`NDP`), not NADP+ (`NAP`), because the hydride distance is measured around sits on the reduced form.



# 01_prepare_and_map
The prepare and map file is originally intended for crystal structure optimization. However, these steps are not required for our purposes, as the crystal structure is already available in the provided PDB file (5OCM).
# 02_distance_analysis
Certain amino acid residues of the enzyme need to be fixed to ensure that the catalytic activity of the active site is maintained. Therefore, the first step is to fix the catalytic amino acids. 

Second, if the substrate orientation is not known, it is possible to define two separate 5 Å regions around the NADPH cofactor and the substrate (2-methyl-1-pyrroline, MePy), respectively, based on the structure generated using Boltz-2. These two regions may overlap and therefore include some of the same residues. Together, they cover neighbouring amino acids which could potentially influence/interact with the catalytic residues.

For this distance analysis, we generated a structural model using Boltz-2 (https://www.tamarind.bio/tools/boltz) containing the enzyme as a homodimer, two NADPH molecules (NDP), and two molecules of 2-methyl-1-pyrroline (MePy).
# 02b_conservation 
In addition to fixing residues involved in catalysis, conserved amino acid residues can also be fixed during sequence design. To identify these positions, BLAST+ can be used to search for homologous sequences or in our case an existing sequence dataset can be analysed. A multiple sequence alignment (MSA) can then be generated to identify highly conserved positions and determine which residues should remain fixed to maintain important structural or functional features of the enzyme.
# 03_contraints
The total number of fixed residues is determined by combining the residues identified through distance analysis and sequence conservation analysis. 
# 04_run_ligandmpnn
When running LigandMPNN, the number of sequences to be generated can be specified. In our case, we selected 1,000 sequences for each design run.
## Commands

Three entry points. `setup.sh` is run once per machine, the other two start the
pipeline:

```bash
bash setup.sh                     # environments and model weights, needs internet
bash run.sh --sequences 100       # full pipeline on a local CUDA GPU
bash START_EVERYTHING.sh 1000 100 # same, but the folding runs on modal.com
```

### Options of `run.sh`

| Option | What it does |
|---|---|
| `--sequences N` | how many designs are generated, default 10 |
| `--folds N` | how often each design is folded, default 10 |
| `--temperature T` | LigandMPNN sampling temperature, default 0.2 |
| `--plddt X` | pLDDT cutoff,`off` by default|
| `--rmsd X` | RMSD cutoff against the folded wild type, `off` by default |
| `--seed N` | random seed, for a reproducible run |
| `--fresh` | ignore earlier results and start over |

`bash run.sh --help` prints the same list.

### Good to know

An interrupted run can simply be started again: finished sequences and structures will not be saved or used.

Steps 1 to 3 are cheap and can be repeated at any time. Steps 6 and 7 can be
rerun on previously folded structures, so changing a threshold does not require
new folding expenditures.

Every setting in `config.sh` can also be set for a single run without editing
the file:

```bash
FILTER_PLDDT=0.93 bash run.sh --sequences 200
```
# 05_postprocess
# 06_esmfold
The structure generation step is based on structure prediction using ESMFold2 (https://app.tamarind.bio/esmfold2). To identify the most likely structural conformation for each generated sequence, each sequence is folded 100 times. The resulting structures are evaluated based on their RMSD, pLDDT score, and substrate orientation.

To select the most suitable predicted structure from the 100 folding predictions, we implemented a weighted average with the RMSD and pLDDT value    
- 06_esmfold_check
- 06c_consensus
- 06g_esmfold2_gpu
# 07_select
