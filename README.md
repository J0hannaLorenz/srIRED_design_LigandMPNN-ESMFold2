# srIRED_design_LigandMPNN-ESMFold2
Computational design of srIRED sequence variants using LigandMPNN. Designed sequences are evaluated with ESMFold2 and compared with the naturally occurring IRED structure. Followed by analyzing their catalytic activity and potential evolutionary optimization, proving new perspectives beyond conventional IRED engineering.

Protocol to redesign enzyme sequences with LigandMPNN followed in Dauparas et. al. 2024 (https://github.com/dauparas/LigandMPNN?tab=MIT-1-ov-file) and Krasnow et. al.2025 (https://github.com/Nicholas-Krasnow/sequence-design-guide)
# OO_setup
To generate IRED variants with amino acid modifications in the wild type (WT) sequence, the LigandMPNN surface needs to be downloaded, and a connection to Python 3 must be established. The code will be executed in the terminal, with the exception of the protein structure prediction step using ESMFold2, which will be used to evaluate the generated sequences. For the ESMFold2 step we used modal (https://modal.com/)
# 01_prepare_and_map
The prepare and map file is originally intended for crystal structure optimization. However, these steps are not required for our purposes, as the crystal structure is already available in the provided PDB file (5OCM).
# 02_distance_analysis
Certain amino acid residues of the enzyme need to keep fixed to ensure that the catalytic activity of the active site is maintained. Therefore, the first step is to fix the catalytic amino acids. 

Second, when the substrate orientation is not completely known, there is the possibility to define two separate 5 Å regions around the NADPH cofactor and the substrate (2-methyl-1-pyrroline, MePy), respectively, based on the structure generated using Boltz-2. These two regions may overlap and therefore include some of the same residues. Together, they cover neighbouring amino acids which could potentially influence/interact with the catalytic residues.

For this distance analysis, we generated a structural model using Boltz-2(https://www.tamarind.bio/tools/boltz) containing the enzyme as a homodimer, two NADPH molecules (NDP), and two molecules of 2-methyl-1-pyrroline (MePy).
# 02b_conservation 
# 03_contraints
# 04_run_ligandmpnn
# 05_postprocess
# 06_esmfold
- 06_esmfold_check
- 06c_consensus
- 06g_esmfold2_gpu
# 07_select
