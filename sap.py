import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import numpy as np

# Black & Mould normalised hydrophobicity
BLACK_MOULD = {
    "A": 0.616, "R": 0.000, "N": 0.236, "D": 0.028, "C": 0.680, "Q": 0.251, "E": 0.043,
    "G": 0.501, "H": 0.165, "I": 0.943, "L": 0.943, "K": 0.283, "M": 0.738, "F": 1.000,
    "P": 0.711, "S": 0.359, "T": 0.450, "W": 0.878, "Y": 0.880, "V": 0.825
}

_AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
             "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
             "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
             "TYR": "Y", "VAL": "V"
}

# Chennamsetty et al. (2009) normalise so glycine is zero, which sets the sign
# convention SAP depends on.
_GLYCINE_BM = BLACK_MOULD["G"]
BLACK_MOULD_CENTRED_ = {
    aa3: round(BLACK_MOULD[aa1] - _GLYCINE_BM, 4) for aa3, aa1 in _AA3_TO_1.items()
}

# Backbone atoms, excluded from the SASA that enters SAP. OXT is included
# because a C-terminal structure carries it and it is not a side-chain atom.
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

# Side-chain SASA of the middle residue of a fully extended Ala-X-Ala
# tripeptide: SAP's normalising denominator.
SIDECHAIN_REF_SASA = {
    "ALA": 67.0, "ARG": 196.0, "ASN": 113.0, "ASP": 106.0, "CYS": 104.0,
    "GLN": 144.0, "GLU": 138.0, "GLY": 1.0, "HIS": 151.0, "ILE": 140.0,
    "LEU": 137.0, "LYS": 167.0, "MET": 160.0, "PHE": 175.0, "PRO": 105.0,
    "SER": 80.0, "THR": 102.0, "TRP": 217.0, "TYR": 187.0, "VAL": 117.0,
}


def load_fv_structure(pdb_path: str, chain_id: str | None = None):
  pdb_file = pdb.PDBFile.read(pdb_path)
  atoms = pdb.get_structure(pdb_file, model=1)
  if chain_id is not None:
    atoms = atoms[atoms.chain_id == chain_id]
  keep = (
      ~struc.filter_solvent(atoms)
      & ~struc.filter_monoatomic_ions(atoms)
      & struc.filter_canonical_amino_acids(atoms)
      & (atoms.element != "H")
  )
  return atoms[keep]


def calculate_sap(
    structure_path: str,
    chain_id: str | None = None,
    radius: float = 5.0,
    hydrophobicity: dict[str, float] | None = None,
    ref_res_sasa: dict[str, float] | None = None,
):
  """Calculate atom-level and residue-level SAP on FV structure."""

  if hydrophobicity is None:
    hydrophobicity = BLACK_MOULD_CENTRED_

  fv_structure = load_fv_structure(structure_path, chain_id=chain_id)

  atom_sasa = np.nan_to_num(
      struc.sasa(fv_structure, probe_radius=1.4, vdw_radii="ProtOr"),
      nan=0.0,
  )

  res_starts = struc.get_residue_starts(fv_structure)

  if ref_res_sasa is None:
    ref_res_sasa = SIDECHAIN_REF_SASA

  sidechain = ~np.isin(fv_structure.atom_name, list(BACKBONE_ATOMS))
  ref_per_atom = np.array(
      [ref_res_sasa.get(res, 100.0) for res in fv_structure.res_name], dtype=float
  )

  rel_sasa = np.where(
      sidechain, np.clip(atom_sasa / ref_per_atom, 0.0, 1.0), 0.0
  )
  atom_h = np.array(
      [hydrophobicity.get(res, 0.0) for res in fv_structure.res_name], dtype=float
  )
  weighted_contrib = rel_sasa * atom_h

  cell_list = struc.CellList(fv_structure, cell_size=radius)
  neighbor_idx = cell_list.get_atoms(
      fv_structure.coord, radius=radius, result_format=struc.CellList.Result.MAPPING
  )
  valid = neighbor_idx >= 0
  safe_idx = np.where(valid, neighbor_idx, 0)
  atom_sap = np.where(valid, weighted_contrib[safe_idx], 0.0).sum(axis=1)

  res_sap = struc.apply_residue_wise(fv_structure, atom_sap, np.mean)
  res_ids = fv_structure.res_id[res_starts]
  res_names = fv_structure.res_name[res_starts]
  res_chains = fv_structure.chain_id[res_starts]
  res_ins = fv_structure.ins_code[res_starts]
  return res_chains, res_ids, res_ins, res_names, res_sap
