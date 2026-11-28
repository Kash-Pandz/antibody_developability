# antibody_developtability

Takes lead antibody and its antigen complex, generates CDR variants by inverse folding, and scores each one for binding, stability and developtability.


## What it does

| Stage | Tool | Output |
|---|---|---|
| 0. Inputs the starting complex | PDBFixer + ANARCI | IMGT-numbered complex on chains H/L/A, plus an interface and confidence report |
| 1. Fold the parent Fv | ABodyBuilder2 | IMGT-numbered H/L PDB |
| 2. Generate CDR variants | AbMPNN (ProteinMPNN fine-tune) | sequences + confidence |
| 3. Sequence liabilities | in-house | deamidation, isomerisation, fragmentation, oxidation, glycosylation sequons, unpaired Cys |
| 4. Sequence properties | Biopython | pI, net charge at formulation and physiological pH, GRAVY, VH/VL charge asymmetry |
| 5. Binding & stability | tmol / `beta2016` | ΔΔG for binding, stability and the VH–VL interface, seed-averaged with a reported sd |
| 6. TAP | in-house, from primary sources | total CDR length, PSH, PPC, PNC, SFvCSP + green/amber/red flags |
| 7. SAP | in-house | spatial aggregation propensity, per-residue and total |
| 8. Rank | Pareto non-dominated sorting | layered ranking on the ΔΔG objectives |


## Installation
1. Install Conda
2. Clone this repository
```bash
git clone https://github.com/Kash-Pandz/antibody_developtability.git
cd antibody_developtability
```
3. Create the environment
```bash
conda env create -f environment.yaml -n antibody_developtability
```
4. Activate the environment
```bash
conda activate antibody_developtability
```

Binding and stability scoring needs tmol, which is left out of the environment
file because the wheel is specific to your PyTorch CUDA build:

```bash
pip install "tmol[cu13]"          # or tmol[cu12]
```

The pipeline runs without it and stops after the developability metrics.

**AbMPNN** needs its weights and a ProteinMPNN-compatible checkout, because it
published weights but no inference code:

```bash
mkdir -p models
curl -L -o models/abmpnn.pt \
  "https://zenodo.org/records/8164693/files/abmpnn.pt?download=1"
sha256sum models/abmpnn.pt
# fd41b40ee0f51974d73e1acb754cd8acaa36b3327543d5d28bcf4aa4e07b4a1b

git clone https://github.com/dauparas/LigandMPNN
export LIGANDMPNN_DIR=/path/to/LigandMPNN
```
