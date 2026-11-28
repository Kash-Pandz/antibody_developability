from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb
from biotite.sequence import ProteinSequence

from pipeline.imgt import IMGT_CDR


KYTE_DOOLITTLE = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
    "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}

_KD_MIN, _KD_MAX = min(KYTE_DOOLITTLE.values()), max(KYTE_DOOLITTLE.values())
KD_TAP_WEIGHTS = {
    aa: 1.0 + (val - _KD_MIN) / (_KD_MAX - _KD_MIN)
    for aa, val in KYTE_DOOLITTLE.items()
}


SALT_BRIDGE_PSH_WEIGHT = KD_TAP_WEIGHTS["GLY"]

SIDECHAIN_REF_SASA = {
    "ALA": 67.0, "ARG": 196.0, "ASN": 113.0, "ASP": 106.0, "CYS": 104.0,
    "GLN": 144.0, "GLU": 138.0, "GLY": 1.0, "HIS": 151.0, "ILE": 140.0,
    "LEU": 137.0, "LYS": 167.0, "MET": 160.0, "PHE": 175.0, "PRO": 105.0,
    "SER": 80.0, "THR": 102.0, "TRP": 217.0, "TYR": 187.0, "VAL": 117.0,
}

RESIDUE_CHARGE = {
    "ASP": -1.0,
    "GLU": -1.0,
    "LYS": 1.0,
    "ARG": 1.0,
    "HIS": 0.1,
}

POS_CHARGED = {"ARG", "LYS"}
NEG_CHARGED = {"ASP", "GLU"}
POS_ATOMS = {"NH1", "NH2", "NE", "NZ"}
NEG_ATOMS = {"OD1", "OD2", "OE1", "OE2"}
BACKBONE_ATOMS = {"N", "CA", "C", "O"}


CDR_ANCHOR_RESIDUES = 2


SURFACE_SASA_CUTOFF = 0.075


GREEN_REGIONS = {
    "total_cdr_length": [(42.0, 55.0)],
    "psh": [(111.40, 167.64)],
    "ppc": [(0.0, 1.34)],
    "pnc": [(0.0, 1.99)],
    "sfvcsp": [(-6.00, 100000.0)],
}

AMBER_REGIONS = {
    "total_cdr_length": [(37.0, 42.0), (55.0, 65.0)],
    "psh": [(95.77, 111.40), (167.64, 211.65)],
    "ppc": [(1.34, 4.24)],
    "pnc": [(1.99, 5.67)],
    "sfvcsp": [(-30.60, -6.00)],
}


@dataclass
class ResidueInfo:
    chain: str
    imgt_num: int
    ins_code: str
    resname: str
    is_cdr: bool
    is_cdr_or_anchor: bool
    is_surface: bool
    is_vicinity_surface: bool
    rel_sc_sasa: float
    heavy_coords: np.ndarray
    pos_atom_coords: np.ndarray
    neg_atom_coords: np.ndarray
    charge: float
    in_salt_bridge: bool = False


def neutralise_salt_bridges(residues: list[ResidueInfo], cutoff: float = 3.2) -> None:
    neutralised = set()
    for i, r1 in enumerate(residues):
        if r1.resname not in POS_CHARGED or len(r1.pos_atom_coords) == 0:
            continue
        for j, r2 in enumerate(residues):
            if i == j or r2.resname not in NEG_CHARGED or len(r2.neg_atom_coords) == 0:
                continue
            dists = struc.distance(r1.pos_atom_coords[:, None, :], r2.neg_atom_coords[None, :, :])
            if float(dists.min()) <= cutoff:
                neutralised.add(i)
                neutralised.add(j)

    for idx in neutralised:
        residues[idx].charge = 0.0
        residues[idx].in_salt_bridge = True


def load_imgt_abodybuilder_residues(
    pdb_path: str,
    chain_ids: tuple[str, str] = ("H", "L"),
    min_rel_sasa: float = SURFACE_SASA_CUTOFF,
    vicinity_cutoff: float = 4.5,
    salt_bridge_cutoff: float = 3.2,
) -> tuple[list[ResidueInfo], dict[str, str]]:
    """Load an ABodyBuilder2 Fv model and annotate residues for TAP scoring."""
    pdb_file = pdb.PDBFile.read(pdb_path)
    atoms = pdb_file.get_structure(model=1)

    mask = (
        np.isin(atoms.chain_id, chain_ids)
        & (~atoms.hetero)
        & (atoms.element != "H")
    )
    atoms = atoms[mask]
    if atoms.array_length() == 0:
        raise ValueError(
            f"No residues found in {pdb_path} for chains {chain_ids}; "
            f"available chains: {sorted(set(pdb_file.get_structure(model=1).chain_id))}"
        )

    atom_sasa = struc.sasa(atoms, vdw_radii="ProtOr")
    sc_mask = ~np.isin(atoms.atom_name, list(BACKBONE_ATOMS))
    sc_atom_sasa = np.where(sc_mask, atom_sasa, 0.0)

    res_starts = struc.get_residue_starts(atoms, add_exclusive_stop=False)
    res_stops = np.append(res_starts[1:], len(atoms))
    res_sc_sasa = struc.apply_residue_wise(atoms, sc_atom_sasa, np.sum)

    cdr_ranges = {
        f"{chain}_{name}": range(lo, hi + 1)
        for chain in chain_ids
        for name, (lo, hi) in IMGT_CDR.items()
    }
    anchor_ranges = {
        f"{chain}_{name}": range(lo - CDR_ANCHOR_RESIDUES, hi + CDR_ANCHOR_RESIDUES + 1)
        for chain in chain_ids
        for name, (lo, hi) in IMGT_CDR.items()
    }

    residues: list[ResidueInfo] = []
    cdr_seqs: dict[str, list[str]] = {name: [] for name in cdr_ranges}

    for start, stop, sc_sasa in zip(res_starts, res_stops, res_sc_sasa):
        res_slice = atoms[start:stop]
        chain_id = str(res_slice.chain_id[0])
        imgt_num = int(res_slice.res_id[0])
        ins_code = str(res_slice.ins_code[0]).strip()
        resname = str(res_slice.res_name[0]).strip()

        matched_cdrs = [
            name for name, pos_range in cdr_ranges.items()
            if name.split("_", 1)[0] == chain_id and imgt_num in pos_range
        ]
        is_cdr = len(matched_cdrs) > 0
        is_cdr_or_anchor = any(
            name.split("_", 1)[0] == chain_id and imgt_num in pos_range
            for name, pos_range in anchor_ranges.items()
        )

        if is_cdr:
            try:
                aa1 = ProteinSequence.convert_letter_3to1(resname)
            except KeyError:
                aa1 = "X"
            for cdr_name in matched_cdrs:
                cdr_seqs[cdr_name].append(aa1)

        ref_sasa = SIDECHAIN_REF_SASA.get(resname, 100.0)
        rel_sc_sasa = float(sc_sasa) / ref_sasa if ref_sasa > 0 else 0.0

        residues.append(
            ResidueInfo(
                chain=chain_id,
                imgt_num=imgt_num,
                ins_code=ins_code,
                resname=resname,
                is_cdr=is_cdr,
                is_cdr_or_anchor=is_cdr_or_anchor,
                is_surface=rel_sc_sasa >= min_rel_sasa,
                is_vicinity_surface=False,
                rel_sc_sasa=rel_sc_sasa,
                heavy_coords=res_slice.coord,
                pos_atom_coords=res_slice.coord[np.isin(res_slice.atom_name, list(POS_ATOMS))],
                neg_atom_coords=res_slice.coord[np.isin(res_slice.atom_name, list(NEG_ATOMS))],
                charge=RESIDUE_CHARGE.get(resname, 0.0),
            )
        )

    neutralise_salt_bridges(residues, cutoff=salt_bridge_cutoff)

    seed_coords_list = [r.heavy_coords for r in residues if r.is_cdr_or_anchor]
    if seed_coords_list:
        seed_coords = np.vstack(seed_coords_list)
        cell_list = struc.CellList(seed_coords, cell_size=vicinity_cutoff)
        for r in residues:
            if not r.is_surface:
                continue
            if r.is_cdr_or_anchor:
                r.is_vicinity_surface = True
                continue
            near_indices = cell_list.get_atoms(r.heavy_coords, radius=vicinity_cutoff)
            if np.any(near_indices != -1):
                r.is_vicinity_surface = True

    cdr_seq_str = {k: "".join(v) for k, v in cdr_seqs.items()}
    return residues, cdr_seq_str


def _psh_weight(residue: ResidueInfo) -> float:
    """Normalised hydrophobicity for PSH, with the salt-bridge substitution.

    A residue locked in a salt bridge takes glycine's value rather than its
    own, so a buried ion pair does not read as a hydrophobic patch.
    """
    if residue.in_salt_bridge:
        return SALT_BRIDGE_PSH_WEIGHT
    return KD_TAP_WEIGHTS.get(residue.resname, 0.0)


def pairwise_patch_score(
    vicinity_surface_residues: list[ResidueInfo],
    mode: str,
    max_dist: float = 7.5,
    min_dist: float = 1.0,
) -> float:
    """Pairwise patch score (PSH, PPC or PNC) over CDR-vicinity surface residues."""
    score = 0.0
    n = len(vicinity_surface_residues)
    for i in range(n):
        for j in range(i + 1, n):
            r1, r2 = vicinity_surface_residues[i], vicinity_surface_residues[j]
            if mode == "psh":
                w1 = _psh_weight(r1)
                w2 = _psh_weight(r2)
            elif mode == "ppc":
                w1 = r1.charge if r1.charge > 0 else 0.0
                w2 = r2.charge if r2.charge > 0 else 0.0
            elif mode == "pnc":
                w1 = -r1.charge if r1.charge < 0 else 0.0
                w2 = -r2.charge if r2.charge < 0 else 0.0
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if w1 <= 0.0 or w2 <= 0.0:
                continue

            d = float(struc.distance(r1.heavy_coords[:, None, :], r2.heavy_coords[None, :, :]).min())
            if d <= max_dist:
                d_eff = max(d, min_dist)
                score += (w1 * w2) / (d_eff ** 2)

    return float(2.0 * score)


def assign_flag(metric: str, value: float) -> str:
    """
    Assign a green, amber or red flag to a calculated metric value.

    Returns:
        the flag colour
    """
    for minval, maxval in AMBER_REGIONS[metric]:
        if minval <= value <= maxval:
            return "amber"

    for minval, maxval in GREEN_REGIONS[metric]:
        if minval <= value <= maxval:
            return "green"

    return "red"


def evaluate_tap_with_flags(pdb_path: str, chain_ids: tuple[str, str] = ("H", "L")) -> dict:
    residues, cdr_seqs = load_imgt_abodybuilder_residues(pdb_path, chain_ids=chain_ids)
    vicinity_surface = [r for r in residues if r.is_vicinity_surface]

    vh_net_charge = sum(
        r.charge for r in residues if r.chain == chain_ids[0] and r.is_surface
    )
    vl_net_charge = sum(
        r.charge for r in residues if r.chain == chain_ids[1] and r.is_surface
    )

    metrics = {
        "total_cdr_length": float(sum(len(s) for s in cdr_seqs.values())),
        "psh": pairwise_patch_score(vicinity_surface, mode="psh"),
        "ppc": pairwise_patch_score(vicinity_surface, mode="ppc"),
        "pnc": pairwise_patch_score(vicinity_surface, mode="pnc"),
        "sfvcsp": float(vh_net_charge * vl_net_charge),
    }

    flags = {f"{k}_flag": assign_flag(k, v) for k, v in metrics.items()}
    overall_flag = "red" if "red" in flags.values() else ("amber" if "amber" in flags.values() else "green")

    return {
        **metrics,
        **flags,
        "overall_flag": overall_flag,
        "cdr_lengths": {name: len(seq) for name, seq in cdr_seqs.items()},
    }
