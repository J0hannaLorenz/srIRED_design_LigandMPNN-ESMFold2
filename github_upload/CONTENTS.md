# What is in this folder

One line per file. The workflow designs new sequences for the homodimeric
imine reductase 5OCM with the cofactor NADPH and the substrate
2-methyl-1-pyrroline, and judges them on predicted structures.

## Start here

| file | what it is |
|---|---|
| `WORKFLOW.md` | the manual: two commands, the five settings, what comes out at the end |
| `GPU_GUIDE.md` | what the machine needs, how to get a card, running times, what is untested |
| `HARDWARE.md` | the hardware list and what is needed to reach a remote GPU |
| `CONTENTS.md` | this overview |
| `setup.sh` | one-off setup: environment, esm package, LigandMPNN, model weights. Checks everything |
| `run.sh` | the one command that does the work. `bash run.sh --help` lists the settings |
| `config.sh` | every setting in one file. All scripts read it |

## The steps, in order

| file | what it does |
|---|---|
| `00_setup.sh` | checks the environment and downloads 5OCM from the RCSB |
| `01_prepare_and_map.sh` | builds the mapping PDB numbering <-> FASTA index |
| `02_distance_analysis.sh` | distance of each of the 291 positions to cofactor and substrate |
| `02b_conservation.sh` | conservation from 3000 related sequences; ships ready, needs no BLAST |
| `03_constraints.sh` | decides per position: fixed or designable (141 / 150) |
| `04_run_ligandmpnn.sh` | generates the sequences |
| `05_postprocess.sh` | drops duplicates, lists mutations, fixes the design names |
| `06g_esmfold2_gpu.sh` | folds on the GPU: dimer A+B, two NADPH, two MePy |
| `06c_consensus.sh` | only with `--folds > 1`: one representative structure per design |
| `06_esmfold_check.sh` | pLDDT and Ca-RMSD, overall and split by pocket and designable positions |
| `07_select.sh` | checks six criteria and writes the ranked table |

### ipSAE (added 2026-12-02)

`selection.tsv` and `SELECTION.md` carry an extra column **`ipsae`**: the
interface score of chains A and B computed from the PAE matrix (Dunbrack
2025). It replaces ipTM for judging the interface, because ipTM is pulled
down by residues that are nowhere near the interface.

- computed by `scripts/ipsae.py`, checked against the reference output of the
  original `ipsae.py` for two Boltz predictions of 5OCM: 0.959257 and
  0.967766, reproduced exactly
- needs the PAE matrix, which `06g_esmfold2_gpu.sh` now writes beside each
  structure as `<name>_pae.npz` (float16, about 0.8 MB per structure). This is
  switched on by `ESMFOLD2_SAVE_PAE="yes"` in `config.sh`
- **the matrix cannot be recovered afterwards.** Structures folded without
  that flag have no ipSAE, and the only way to get one is to fold again
- `FILTER_IPSAE` in `config.sh` is the threshold. It stands at `0`, which
  means the value is reported but nothing is filtered on it - neither the
  reference implementation nor its documentation gives a cut-off, so read one
  off your own distribution first. For orientation: the wild-type Boltz
  prediction reaches 0.959
- a design whose PAE matrix is missing is **never** rejected on this
  criterion; an empty cell means "not measured", not "bad"

### Overall score and ranking (added 2026-12-02)

`selection.tsv` and `SELECTION.md` gained `rank`, `score`, the five single
desirabilities `score_hydride`, `score_n10`, `score_rmsd`, `score_plddt`,
`score_ipsae`, plus `score_missing` and `is_wt`.

This is purely additive: **the six criteria and the `passed` column are
unchanged.** The score only sorts the designs that already passed.

- the reference is the folded wild type, the same one the hydride, N10 and
  RMSD criteria already use. Each quantity becomes a desirability between 0
  and 1 via `1 / (1 + (deviation / halfwidth)^2)`, so 1 means "like the wild
  type"
- the halfwidth is the real judgement: the deviation at which the
  desirability has fallen to one half. Set it to the deviation you consider
  meaningful. The defensible way to find it is the reproducibility of the
  measurement - fold one sequence several times (`ESMFOLD2_FOLDS` above 1)
  and read `hydride_sd` and `plddt_sd` from step 8
- combined as a **weighted geometric** mean, so a design that is hopeless in
  one respect cannot be rescued by the others
- weights in `config.sh` as `SCORE_W_*`. They need not add up to 1, only
  their ratios matter. Default: hydride 0.35, N10 0.25, RMSD 0.15,
  pLDDT 0.10, ipSAE 0
- `SCORE_W_IPSAE` is 0 on purpose: every design is the same homodimer and the
  designed positions sit in the active site, not in the dimer interface, so
  ipSAE is expected to be nearly constant and would carry weight without
  carrying information. Check the spread of the `ipsae` column yourself and
  raise it if it is wide
- a quantity missing for a design drops out of the mean and is named in
  `score_missing`. **Side effect to keep in mind:** such a row was scored on
  fewer quantities, so its score is not strictly comparable - if the dropped
  quantity was below that design's average, dropping it raises the score
- the wild type appears as its own row, marked `is_wt`, with `passed` =
  reference, exempt from filtering and without a rank

### Choosing one structure out of N folds (step 8, extended 2026-12-02)

With `ESMFOLD2_FOLDS` above 1 each sequence is folded several times and
`06c_consensus.sh` condenses the replicates into one structure. How they are
weighted is now selectable with `CONSENSUS_WEIGHT_BY`:

| setting | what it weights by |
|---|---|
| `population` (default) | how many replicates agree - a frequency estimate |
| `plddt` | each replicate by its own confidence |
| `both` | the two combined |

**None of these picks a replicate by quality, and that is deliberate.** Taking
the best of 100 folds means taking the luckiest noise draw: it makes every
design look better than it is, and it helps most the designs whose folds
scatter widely - so it would rank unreliable designs above reliable ones. The
workflow therefore averages and reports the spread (`hydride_sd`, `plddt_sd`)
instead. If you want one *genuine* structure rather than an average, that is
what `CONSENSUS_REPRESENTATIVE="nearest"` is for: the replicate closest to the
consensus, chosen by agreement and not by score.

Checked with four constructed replicates - three tight ones at 0.05 A with
pLDDT 0.95 and one outlier at 1.0 A with pLDDT 0.60. Two clusters were found,
and the outlier's weight fell from 0.25 (population) to 0.17 (plddt) to 0.07
(both), while the chosen representative stayed the same in every mode.

### Core analysis (added 2026-12-02)

Columns `core_n`, `core_hydrophobic`, `core_hydrophobic_delta`,
`core_buried_polar` and the desirability `score_core`. Reported only;
`SCORE_W_CORE` is 0, so it does not affect the ranking until you raise it.

The question it answers: did the redesign damage the hydrophobic core, or
bury something that does not belong buried? Those are the two ways a
LigandMPNN redesign costs stability without touching the catalytic geometry.

- burial by **neighbour count**, not solvent-accessible surface: for each
  residue, how many others have their heavy-atom centroid within
  `CORE_RADIUS`. From `CORE_MIN_NEIGHBOURS` upwards it counts as core. No
  external tool, and reproducible
- the defaults are measured, not guessed: 10 A and 20 mark 32-33 % of
  residues as core, of which 68 % are hydrophobic, and the two independent
  wild-type predictions agree to one percentage point
- `core_buried_polar` **excludes the protected positions**. The active site is
  meant to hold buried polar residues (S94, D170, T93 ...); counting those
  would measure the catalytic machinery instead of a packing defect
- checked by deliberately mutating 12 hydrophobic core positions to ASP: the
  hydrophobic fraction fell from 0.660 to 0.536 and `core_buried_polar` rose
  from 20 to 32, so the measure does react to the damage it is meant to catch

## Python parts

| file | what it does |
|---|---|
| `scripts/ocm_lib.py` | shared helpers: reading PDB files, FASTA, CSV |
| `scripts/prepare_structure.py` | cleans a crystal structure (not used here, the input is ready) |
| `scripts/chain_mapping.py` | PDB numbering to FASTA index, per chain |
| `scripts/distance_analysis.py` | shortest distance from every position to each ligand |
| `scripts/conservation_analysis.py` | how often the wild-type residue occurs in the homologues |
| `scripts/build_constraints.py` | turns distance and conservation into the fixed/designable decision |
| `scripts/postprocess_designs.py` | deduplicates, counts mutations, assigns stable names |
| `scripts/esmfold2_gpu.py` | the folding loop on the card, with resume and a time estimate |
| `scripts/consensus.py` | condenses the replicates of a design into one structure |
| `scripts/density_pick.py` | picks the replicate where the distribution of pLDDT and RMSD is densest |
| `modal/fold_on_modal.py` | folds on modal.com and returns only the chosen structure per design |
| `modal/MODAL.md` | how to set that up, what it costs, what is untested |
| `scripts/esmfold_check.py` | pLDDT and the three RMSD values per design |
| `scripts/select_designs.py` | the six criteria, the substrate geometry, the ranked table |
| `scripts/gpu_setup.sh` | the GPU part of the setup on its own, if you want only that |

## Inputs

| file in `input/` | what it is |
|---|---|
| **`WT_5OCM_homodimer_NDP_MePy.pdb`** | **the one structural basis** (since 2026-12-02). Chains A and B, 291 residues each, numbered 1..291, so the PDB numbers equal the FASTA index. Four heteroatom groups, all named `LIG`: chains C/D the cofactor (48 atoms, NADPH), chains E/F the substrate (6 atoms, 2-methyl-1-pyrroline). Both pockets occupied |
| `WT_5OCM_NDP_homodimer.cif` | the folded wild type. It is not read from `input/` - steps 6 and 7 look for it in `esmfold/structures/`, recognising it by the "WT" in its name |

Changed on 2026-12-02: `homodimer_AB_NAP_MePy.pdb` (a Boltz prediction, numbered 3..293, ligands named `NAP` and `MEP`) is deliberately no longer used. The residue numbers in `CATALYTIC` and `FIRST_SHELL` were lowered by 2 to match the new numbering, and `ESM_REF_OFFSET` went from 2 to 0.

## Intermediate results in `work/`

| file | what it holds |
|---|---|
| `mapping.csv` | FASTA position 1..291 to PDB number in chains A and B |
| `distances.csv` | shortest distance from each position to cofactor and substrate |
| `conservation.csv` | how conserved each position is among 3000 homologues |
| `constraints.csv` | the decision per position, with the reason |
| `fixed_residues.txt`, `designable_residues.txt` | the same decision as plain lists for LigandMPNN |
| `symmetry_residues.txt`, `symmetry_weights.txt` | couple chains A and B so both carry the same sequence |
| `designs.tsv` | the finished designs with confidences and mutation lists |
| `designs_for_af2.fasta`, `designs_chainA.fasta` | the same sequences as FASTA, wild type first |
| `design_names.tsv` | which name belongs to which sequence, so names stay stable across runs |
| `used_seeds.txt` | which random seeds have been run |
| `consensus.tsv` | with repeat folding: clusters, weights and spread per design |
| `esmfold_rmsd.tsv` | the RMSD table from step 06 |
| `selection.tsv` | the final ranked table |
| `srired_pool/` | the 3000 related sequences and the alignment the conservation comes from |
| `*_report.txt` | the log of each step, to look up what was computed |

## Results

| folder | what is in it |
|---|---|
| `outputs/5ocm_T0.2_seed<seed>/` | the raw LigandMPNN output per run: `seqs/` the sequences, `backbones/` the structures, `stats/` the confidences |
| `esmfold/structures/` | the structure used per design (mmCIF) |
| `esmfold/replicates/` | with `--folds > 1`: every replicate, kept |
| `esmfold/RESULTS.md` | pLDDT and the three RMSD values per design |
| `esmfold/SELECTION.md` | the ranked table with every column, and what each column means |
| `logs/` | one log per run of `run.sh` |
