# =====================================================================
# Central configuration for the 5OCM workflow.
# This is the only file you need to edit. Every script reads it.
#
# Every setting below can also be given from outside, for one run only:
#   FILTER_PLDDT=0.93 bash run.sh --sequences 100
# which is why they are written as "${NAME:-default}". run.sh uses this
# for its --plddt and --rmsd switches.
# =====================================================================

# --- Paths -----------------------------------------------------------
# The folder this workflow lives in (set automatically)
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Your LigandMPNN installation (the folder that holds run.py).
# setup.sh clones it here.
LIGANDMPNN_DIR="${LIGANDMPNN_DIR:-$HOME/LigandMPNN}"

# Conda environment for LigandMPNN
CONDA_ENV="${CONDA_ENV:-ligandmpnn_env}"

# BLAST database for the conservation analysis (without file extension).
# Not needed here: the finished conservation data ships with this package.
BLAST_DB="${BLAST_DB:-$HOME/Documents/dbs/uniref50}"

# Which sequence source determines the conservation?
#   uniref50 = broad search against UniRef50 (the whole Rossmann superfamily)
#   srired   = family-specific pool of 3000 imine reductases
#
# Note: that pool is a SET OF SEQUENCES, not a structure. The conservation
# comes from it alone and has nothing to do with any PDB file.
CONSERVATION_SOURCE="srired"

# Conservation from a real multiple alignment instead of from BLAST HSPs.
# Leave empty to count HSPs instead. The alignment ships with this package,
# so step 3 needs no BLAST installation.
CONSERVATION_MSA="$PROJ/work/srired_pool/msa_clustalo.fasta"

# Only for CONSERVATION_SOURCE="srired": prepared database and hit file
SRIRED_DB="$PROJ/work/srired_pool/srired_db"
SRIRED_HITS="$PROJ/work/srired_pool/blast_hits_srired.tsv"

# --- Structure -------------------------------------------------------
PDB_ID="5OCM"
# The crystal structure 5OCM is deliberately NOT used anywhere. Nothing
# reads PDB_RAW any more: step 1a reports on PDB_CLEAN, and 00_setup.sh no
# longer downloads anything. The only line left that would read it is the
# cleaning step 1b, which never runs because SKIP_PREPARE="yes". It is kept
# pointing at the design structure so that even that dormant branch could
# not pull in a crystal structure.
PDB_RAW="$PROJ/input/WT_5OCM_homodimer_NDP_MePy.pdb"
PDB_CLEAN="$PROJ/input/WT_5OCM_homodimer_NDP_MePy.pdb"   # input for LigandMPNN
#
# THE ONE STRUCTURAL BASIS OF THE WHOLE ANALYSIS:
#   WT_5OCM_homodimer_NDP_MePy.pdb  (changed on 2026-12-02)
#   chains A/B, 291 residues each, residue numbers 1..291 (offset 0, so the
#   PDB numbers are identical to the FASTA index)
#   4 heteroatom groups, ALL named LIG: chains C/D = cofactor (48 atoms
#   each, NADPH), chains E/F = substrate (6 atoms each, 2-methyl-1-pyrroline)
#   both pockets occupied
#
#   Replaces homodimer_AB_NAP_MePy.pdb (Boltz prediction, numbers 3..293,
#   ligands named NAP and MEP), which is deliberately no longer used.
#
# PDB_CLEAN is a finished structure (a prediction with substrate and
# cofactor), not derived from PDB_RAW. That is why step 1 is skipped:
SKIP_PREPARE="yes"
CHAINS="${CHAINS:-A,B}"                            # chains of the homodimer

# Residue names of the ligands in the PDB file.
#   NAP = NADP+, NDP = NADPH, NAD = NAD+, NAI = NADH
# In WT_5OCM_homodimer_NDP_MePy.pdb the cofactor AND the substrate are both
# called LIG, so the name alone cannot tell them apart. They are separated by
# atom count instead - see LIGAND_SPLIT_SIZE below (48 atoms = cofactor,
# 6 atoms = substrate).
LIGAND_RESNAMES="LIG"

# Heteroatoms that stay in the cleaned file (cofactor and any ions)
KEEP_HET="LIG,NAP,NDP,MEP,CYI,MG,ZN,CA,NA,K,CL,SO4,PO4"

# --- Constraints -----------------------------------------------------
# Which numbering do the two lists below use?
#   pdb:A   = residue numbers as in chain A of the PDB file (default)
#   fasta   = index 1..N in the FASTA sequence
# The lists below use the PDB numbers of the design structure. In
# WT_5OCM_homodimer_NDP_MePy.pdb those are 1..291, identical to the FASTA
# index (offset 0). All numbers were therefore lowered by 2 on 2026-12-02,
# when the old structure numbered 3..293 was replaced. Checked residue by
# residue: every position carries the same amino acid as before.
NUMBERING="pdb:A"

# The catalytic centre - never mutated
CATALYTIC="D170,W178,S94"
# in the old structure (3..293) these were: D172,W180,S96

# First-shell residues - never mutated
FIRST_SHELL="L92,T93,G117,A118,I119,M120,A121,I122,L174,M177,W208,F215,D232,A233,T234,T237,H238,T241"
# in the old structure (3..293): L94,T95,G119,A120,I121,M122,A123,I124,L176,M179,W210,F217,D234,A235,T236,T239,H240,T243

# Also fix everything within this distance (A) of a ligand.
# Leave empty ("") to use only the lists above.
# This applies to both ligand groups, so to the cofactor pocket AND the
# substrate pocket.
FIX_WITHIN_DIST="${FIX_WITHIN_DIST:-5.0}"

# --- Structure used for the distance analysis ------------------------
DISTANCE_STRUCTURE="$PROJ/input/WT_5OCM_homodimer_NDP_MePy.pdb"
DISTANCE_CHAINS="A,B"
DISTANCE_MAPPING="$PROJ/work/mapping.csv"
# Ligand groups are told apart by atom count: from this value up a ligand
# copy counts as the cofactor (NADP has 48 heavy atoms), below it as the
# substrate. Safer than the chain name, because structure predictors assign
# chain letters differently.
LIGAND_SPLIT_SIZE="40"

# Shell radii for the distance analysis (reporting only)
SHELL1="4.5"
SHELL2="8.0"

# Also fix conserved positions? ("yes" / "no")
FIX_CONSERVED="yes"
# Criterion: a position counts as conserved when the wild-type amino acid
# occurs in at least FREQ_WT_THRESHOLD of the homologues.
# CONSERVATION_THRESHOLD at 1.01 switches the entropy criterion off, so that
# the frequency alone decides.
CONSERVATION_THRESHOLD="${CONSERVATION_THRESHOLD:-1.01}"   # 1 - H/log2(20); >1 = off
FREQ_WT_THRESHOLD="${FREQ_WT_THRESHOLD:-0.60}"        # frequency of the wild-type amino acid

# --- Design run ------------------------------------------------------
# Dimer coupling: "homo" uses --homo_oligomer 1, "symmetry" uses explicit
# symmetry groups. We use symmetry groups, which couple each designable
# position to its partner in the other chain.
DIMER_MODE="symmetry"

MODEL_TYPE="ligand_mpnn"
CHECKPOINT="${CHECKPOINT:-$LIGANDMPNN_DIR/model_params/ligandmpnn_v_32_010_25.pt}"
TEMPERATURES="${TEMPERATURES:-0.2}"   # this package is meant for 0.2
# Higher values give more diversity but a lower score: measured 0.498 at
# T 0.1, 0.489 at 0.2, 0.417 at 0.5. Several temperatures in one run are
# possible ("0.1 0.2 0.3") but are deliberately not intended here.
NUMBER_OF_BATCHES="${NUMBER_OF_BATCHES:-100}"   # number of sequences; set with run.sh --sequences
BATCH_SIZE="${BATCH_SIZE:-1}"                  # keep at 1 on CPU
# Random seed. The same seed gives exactly the same sequences, which is why
# it can be overridden from outside: run.sh picks a new, unused seed for
# every new run so that genuinely new sequences are produced. 111 was the
# first run.
SEED="${SEED:-111}"
OUT_DIR="$PROJ/outputs"
WORK_DIR="$PROJ/work"

# --- Step 6: structure check (RMSD and pLDDT) -------------------------
# The quality measure is the Ca-RMSD against the folded wild type and
# against chain A of the design structure. The folder with the folded
# structures can be set from outside:
#   ESM_PDB_DIR=... bash 06_esmfold_check.sh
ESM_PDB_DIR="${ESM_PDB_DIR:-}"  # empty = esmfold/structures
# The structure every design is compared against. This is the ESMFold2
# prediction of the wild type, NOT the Boltz input: both sides of the
# comparison then come from the same predictor, so the systematic
# difference between the two methods cancels out. Measured, that
# difference is 0.72 A on this pair of files.
ESM_WT_REFERENCE="${ESM_WT_REFERENCE:-$PROJ/esmfold/structures/WT_5OCM_homodimer_NDP_MePy_ESMFold2_.pdb}"
# The Boltz input stays available as the second reference (the template
# the sequences were designed on), reported in the rmsd_template columns.
ESM_TEMPLATE_REFERENCE="${ESM_TEMPLATE_REFERENCE:-$PDB_CLEAN}"
ESM_REF_OFFSET="${ESM_REF_OFFSET:-0}"              # PDB number minus sequence index (1..291 -> 0)

# Emergency only: fold with the old single-chain ESMFold instead of using
# the structures from step 7. Downloads 8.4 GB on first use.
ESM_FOLD_LOCAL="${ESM_FOLD_LOCAL:-no}"
ESM_CONDA_ENV="$CONDA_ENV"      # environment that holds torch/transformers
ESM_DEVICE="${ESM_DEVICE:-cpu}"                # "cuda", "cpu" or "mps"
ESM_CHUNK_SIZE="${ESM_CHUNK_SIZE:-64}"             # smaller = less memory, slower

# --- ESMFold2 --------------------------------------------------------
# Unlike the old ESMFold, ESMFold2 can predict complexes AND ligands, so
# the dimer plus cofactor plus substrate in one go.
ESMFOLD2_MODE="${ESMFOLD2_MODE:-gpu}"
ESMFOLD2_MODEL="${ESMFOLD2_MODEL:-biohub/ESMFold2-Fast}"   # or biohub/ESMFold2 (more accurate, slower)
ESMFOLD2_PRECISION="${ESMFOLD2_PRECISION:-fp8}"        # fp8 halves the memory the weights need and
                                # runs on any CUDA card; bf16 needs about
                                # 13 GB instead of 7 GB
ESMFOLD2_NUM_LOOPS="${ESMFOLD2_NUM_LOOPS:-3}"                  # the library default is 20 (more accurate, slower)
ESMFOLD2_NUM_SAMPLING_STEPS="${ESMFOLD2_NUM_SAMPLING_STEPS:-50}"        # the library default is 100
ESMFOLD2_DIMER="${ESMFOLD2_DIMER:-yes}"                    # "no" = a single chain, without ligands
ESMFOLD2_POCKET="${ESMFOLD2_POCKET:-yes}"                   # steer the substrate into the pocket
# Ligands: NDP = NADPH, NAP = NADP+. NOT "NAD", which is a different molecule.
ESMFOLD2_COFACTOR_CCD="${ESMFOLD2_COFACTOR_CCD:-NDP}"
ESMFOLD2_SUBSTRATE_SMILES="${ESMFOLD2_SUBSTRATE_SMILES:-CC1=NCCC1}"   # 2-methyl-1-pyrroline
# "yes" folds the wild type as well. It is the reference for the RMSD and
# for the substrate comparison, so leave this on unless you already have a
# folded wild type in the output folder.
ESMFOLD2_WITH_WT="${ESMFOLD2_WITH_WT:-no}"
# Which sequences get folded. The default is every design from step 5 plus
# the wild type; step 7 rebuilds that list whenever designs have been
# added. An input set from outside takes precedence:
#   ESMFOLD2_INPUT=... bash 06g_esmfold2_gpu.sh
ESMFOLD2_INPUT="${ESMFOLD2_INPUT:-$WORK_DIR/designs_chainA.fasta}"
ESMFOLD2_OUT="${ESMFOLD2_OUT:-$PROJ/esmfold/structures}"
# Separate conda environment for the esm package (needs Python >= 3.12).
# setup.sh creates it.
ESMFOLD2_CONDA_ENV="${ESMFOLD2_CONDA_ENV:-esmfold2_env}"
ESMFOLD2_DEVICE="${ESMFOLD2_DEVICE:-cuda}"          # "cuda" on the GPU machine, "cpu" otherwise

# --- Repeat folding and consensus (step 8) --------------------------
# ESMFold2 is stochastic: its diffusion head draws random noise, so the same
# sequence folded twice with two different seeds gives two slightly different
# structures. With more than one fold per sequence the folding step writes
# <design>__repNNN.cif, each replicate with its own seed, and step 8
# condenses them into one representative.
#
# 1 means: fold once, no consensus step (the default - see the note on
# running time in WORKFLOW.md before raising this).
ESMFOLD2_FOLDS="${ESMFOLD2_FOLDS:-1}"
ESMFOLD2_REPLICATE_DIR="${ESMFOLD2_REPLICATE_DIR:-$PROJ/esmfold/replicates}"
# How many of those replicates are produced in one pass through the model.
# The expensive part - the language model and the folding trunk - runs once
# per pass, and the diffusion head then yields this many structures from it.
# Larger is faster but needs more GPU memory. Lower it to 2 or 1 if the
# card runs out of memory.
ESMFOLD2_SAMPLE_BATCH="${ESMFOLD2_SAMPLE_BATCH:-5}"
# Two replicates count as agreeing when their RMSD is below this, in Angstrom.
CONSENSUS_CUTOFF="${CONSENSUS_CUTOFF:-0.75}"
# Which structure represents a design:
#   typical = the replicate whose measured values - pLDDT, Ca-RMSD against the
#             folded wild type, hydride distance, N10->D172 - sit where the
#             distribution over the replicates is densest (default). Always a
#             real structure, so the geometry is intact.
#   mean    = the weighted average of the replicate coordinates
#   nearest = the genuine replicate closest to that average
CONSENSUS_REPRESENTATIVE="${CONSENSUS_REPRESENTATIVE:-typical}"
# Which measures decide which replicate represents a design:
#   plddt_rmsd = pLDDT and the Ca-RMSD against the folded wild type
#                (default). The catalytic distances and the substrate
#                orientation are measured and reported in the final
#                table, where they tell the designs apart - but they do
#                not choose the structure.
#   all        = those two plus the hydride distance and N10->D172
CONSENSUS_PICK_ON="${CONSENSUS_PICK_ON:-plddt_rmsd}"
# Warn when averaging strains the backbone by more than this (Angstrom)
# beyond what a single replicate already deviates.
CONSENSUS_STRAIN_WARN="${CONSENSUS_STRAIN_WARN:-0.15}"
# How the replicates are weighted when they are averaged.
#   population  the share of replicates that agree (default). A frequency
#               estimate: "what did this sequence fold into most often".
#   plddt       each replicate by its own confidence, so a fold the model was
#               sure about pulls the average harder.
#   both        the two combined.
# None of these PICKS a replicate by quality, and that is deliberate. Taking
# the best of 100 folds means taking the luckiest noise draw: it makes every
# design look better than it is, and it helps most the designs whose folds
# scatter widely - so it would rank unreliable designs above reliable ones.
# If you want ONE genuine structure rather than an average, that is what
# CONSENSUS_REPRESENTATIVE="nearest" is for: it takes the replicate closest
# to the consensus, chosen by agreement and not by score.
CONSENSUS_WEIGHT_BY="${CONSENSUS_WEIGHT_BY:-population}"

# --- Step 7: selecting from many designs -----------------------------
# Thresholds for 07_select.sh. The order of the checks is deliberate: the
# hydride distance comes before the RMSD, because the RMSD only sees the
# protein backbone and cannot tell that a substrate is sitting the wrong
# way round in the pocket.
FILTER_HYDRIDE_MIN="${FILTER_HYDRIDE_MIN:-3.0}"   # C4N->C11, lower bound (closer = repulsion)
FILTER_HYDRIDE_MAX="${FILTER_HYDRIDE_MAX:-3.6}"   # upper bound (further = no hydride transfer)
FILTER_N10_DELTA="${FILTER_N10_DELTA:-0.3}"     # N10->D172 may be at most this much worse than
                           # in the wild type
FILTER_PLDDT="${FILTER_PLDDT:-0.90}"        # minimum confidence of the prediction
FILTER_RMSD="${FILTER_RMSD:-off}"        # "off" = report the Ca-RMSD in the table but do
                           # not reject on it. The measured difference between the
                           # two prediction methods is 0.72 A on these files, so a
                           # threshold below that would filter noise. Set a number
                           # here once the distribution over all designs is known.
FILTER_SYMMETRY="${FILTER_SYMMETRY:-0.15}"     # the two pockets of the dimer may differ by at
                           # most this much
# ipSAE of the two chains (Dunbrack 2025): the interface score computed from
# the PAE matrix between chain A and chain B. It replaces ipTM, which is
# dragged down by residues that are not part of the interface at all.
#   0    = report the value but do not filter on it (the setting to start with)
#   >0   = reject designs below this value
# A design whose PAE matrix is missing is NEVER rejected by this criterion,
# so an old run without --save-pae still works.
# Deliberately 0 for now: no threshold is given in the reference
# implementation or its documentation, so a sensible cut-off has to be read
# off your own distribution first. For orientation, the wild-type Boltz
# prediction of 5OCM reaches 0.959.
FILTER_IPSAE="${FILTER_IPSAE:-0}"

# --- Overall score and ranking (step 7) ------------------------------
# These settings do not filter anything. They only decide the ORDER of the
# designs that already passed the six criteria above - the columns score and
# rank. The column "passed" is untouched by all of this.
#
# How it works: every quantity is turned into a desirability between 0 and 1,
# measured against the FOLDED WILD TYPE, and the desirabilities are combined
# as a weighted geometric mean. Geometric, so that one hopeless quantity
# cannot be outvoted by the others. A quantity that is missing for a design
# drops out of the mean and is named in the column score_missing - it does
# not count as zero.
#
# The halfwidth is the deviation from the wild type at which the desirability
# has fallen to one half. It is the real judgement in here, so set it to the
# deviation you consider meaningful. The defensible way to find it: fold ONE
# sequence several times (ESMFOLD2_FOLDS above 1) and read hydride_sd and
# plddt_sd from step 8. A halfwidth near that spread means "further from the
# wild type than the prediction noise explains".
SCORE_HALF_HYDRIDE="${SCORE_HALF_HYDRIDE:-0.15}"   # A, hydride distance vs the WT
SCORE_HALF_N10="${SCORE_HALF_N10:-0.30}"           # A, N10->D170, one-sided:
                                                   # closer than the WT is not punished
SCORE_HALF_RMSD="${SCORE_HALF_RMSD:-0.56}"         # A, Ca-RMSD against the folded WT
                                                   # (the noise figure from FILTER_RMSD)
SCORE_PLDDT_FLOOR="${SCORE_PLDDT_FLOOR:-0.70}"     # pLDDT counting as 0
SCORE_IPSAE_FLOOR="${SCORE_IPSAE_FLOOR:-0.80}"     # ipSAE counting as 0

# Weights. Freely choosable, and they do NOT have to add up to 1 - only
# their ratios matter, so 35/25/15/10 behaves exactly like 0.35/0.25/0.15/0.10.
# Raising one weight makes that quantity count more for the ORDER of the
# designs and all others correspondingly less. A weight of 0 leaves the
# quantity out of the score, while its column is still reported.
# The default puts the emphasis on catalysis: the hydride path first, then
# the substrate's contact with D170, then the integrity of the fold.
SCORE_W_HYDRIDE="${SCORE_W_HYDRIDE:-0.35}"   # path of the hydride, C4N->C11
SCORE_W_N10="${SCORE_W_N10:-0.25}"           # substrate nitrogen to the catalytic acid
SCORE_W_RMSD="${SCORE_W_RMSD:-0.15}"         # does the backbone still match the WT
SCORE_W_PLDDT="${SCORE_W_PLDDT:-0.10}"       # confidence of the prediction
# ipSAE at 0 on purpose, and this is a judgement you should check yourself:
# every design here is the SAME homodimer, the designed positions sit in the
# active site and not in the dimer interface, so ipSAE is expected to be
# nearly constant across designs - it would then carry weight without
# carrying information. It becomes interesting as a WARNING when a design
# damages the dimer; FILTER_IPSAE is the better place for that. Look at the
# spread of the ipsae column over your first folds: if it is wide, raise this.
SCORE_W_IPSAE="${SCORE_W_IPSAE:-0}"

# --- Core analysis (step 7) ------------------------------------------
# How well packed is the hydrophobic core, and does the design bury things
# that do not belong buried? Reported as the columns core_n,
# core_hydrophobic, core_hydrophobic_delta and core_buried_polar.
#
# Burial is measured by neighbour count, not by solvent-accessible surface:
# for each residue, how many others have their heavy-atom centroid within
# CORE_RADIUS. From CORE_MIN_NEIGHBOURS upwards a residue counts as core.
# The defaults are measured, not guessed: on this project's structures 10 A
# and 20 mark 32 to 33 percent of residues as core, of which 68 percent are
# hydrophobic, and the two independent wild-type predictions agree to one
# percentage point.
CORE_RADIUS="${CORE_RADIUS:-10.0}"
CORE_MIN_NEIGHBOURS="${CORE_MIN_NEIGHBOURS:-20}"
# core_buried_polar counts polar and charged residues in the core, EXCLUDING
# the protected positions. That exclusion is deliberate: the active site is
# meant to hold buried polar residues (S94, D170, T93 and so on), and
# counting those would measure the catalytic machinery instead of a packing
# defect. A value clearly above the wild type's means the design has buried
# something that will cost stability.
SCORE_HALF_CORE="${SCORE_HALF_CORE:-0.05}"   # 5 percentage points of hydrophobic
                                             # core fraction vs the WT
SCORE_W_CORE="${SCORE_W_CORE:-0}"            # weight in the overall score; 0 =
                                             # report only. Look at the spread
                                             # over your designs first.
FILTER_TOP="${FILTER_TOP:-10}"            # how many of the best are listed in the report
