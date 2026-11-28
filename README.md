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

AbMPNN needs its weights and a ProteinMPNN-compatible checkout, because it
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

## Run

Input the starting complex once per target - a cofolded model (AF3 or similar) or a experimental structure:

```bash
python -m pipeline.complex_io --input model.cif --out-dir example/
```

This detects which chains are VH, VL and antigen rather than taking them on
trust, renumbers the variable domains to IMGT, repairs a crystal structure with
PDBFixer, and reports the paratope, epitope and per-region confidence.

Missing side-chain atoms are rebuilt; missing *residues* are reported as chain
breaks and flagged if they fall in a CDR, but not modelled unless you pass
`--rebuild-missing-residues` — a rebuilt CDR loop is a prediction carrying a
crystal structure's provenance.

Then run the pipeline against the normalised complex, which needs no chain
flags:

```bash
python -m pipeline.cli \
  --heavy  QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHW... \
  --light  DIQMTQSPSSLSASVGDRVTITCRASQGISSALAWY... \
  --output-dir ./output \
  --num-seqs 20
```

Add `--complex-structure parent_complex.pdb` to enable binding and stability
scoring and the Pareto ranking; without it the run stops after the
developability metrics. `python -m pipeline.cli --help` lists everything.


## References

* Raybould et al., *Five computational developability guidelines for
  therapeutic antibody profiling*, PNAS 2019; and the updated TAP protocol,
  2024 - TAP metrics and thresholds.
* Chennamsetty et al., *Design of therapeutic proteins with enhanced stability*,
  PNAS 2009 - SAP.
* Abanades et al., *ImmuneBuilder*, Commun Biol 2023 - ABodyBuilder2.
* Dreyer et al., *Inverse folding for antibody sequence design using deep
  learning*, arXiv:2310.19513 - AbMPNN.
* Dauparas et al., *Robust deep learning-based protein sequence design using
  ProteinMPNN*, Science 2022.
