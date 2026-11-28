"""Read, repair and IMGT-renumber an antibody-antigen complex."""

from __future__ import annotations

import typing as t
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import numpy as np
from loguru import logger

from pipeline.imgt import IMGT_CDR, chain_class
from pipeline.utils.anarci_utils import number_sequence


IMGT_CRUCIAL: dict[int, set[str]] = {
    23: {"C"},
    41: {"W"},
    104: {"C"},
    118: {"F", "W"},
}

#: Heavy-atom distance in angstrom defining an antibody-antigen contact.
CONTACT_CUTOFF = 4.5

#: Chain identifiers the rest of the pipeline expects.
HEAVY_CHAIN = "H"
LIGHT_CHAIN = "L"
ANTIGEN_CHAIN = "A"

#: Extensions read as mmCIF; everything else is read as PDB.
CIF_SUFFIXES = frozenset({".cif", ".mmcif", ".bcif"})


def read_any(path: str | Path) -> struc.AtomArray:
    """
    Read the first model of a PDB or mmCIF file, protein heavy atoms only.

    Args:
        path: structure file

    Returns:
        AtomArray of protein heavy atoms
    """
    path = Path(path)
    extra = ["b_factor", "occupancy"]

    if path.suffix.lower() in CIF_SUFFIXES:
        atoms = pdbx.get_structure(
            pdbx.CIFFile.read(str(path)), model=1, extra_fields=extra
        )
    else:
        atoms = pdb.PDBFile.read(str(path)).get_structure(model=1, extra_fields=extra)

    return atoms[struc.filter_amino_acids(atoms) & (atoms.element != "H")]


def fix_structure(
    input_path: str | Path,
    output_path: str | Path,
    *,
    rebuild_missing_residues: bool = False,
    seed: int = 42,
) -> dict:
    """
    Repair a structure with PDBFixer: nonstandard residues, heterogens, atoms.

    Args:
        input_path: structure to repair
        output_path: where the repaired PDB is written
        rebuild_missing_residues: build absent residues as well as absent
            atoms. Off by default 
        seed: passed to ``addMissingAtoms``, which is otherwise stochastic

    Returns:
        report of what was found and what was changed
    """
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() in CIF_SUFFIXES:
        with open(input_path) as handle:
            fixer = PDBFixer(pdbxfile=handle)
    else:
        fixer = PDBFixer(filename=str(input_path))

    fixer.findMissingResidues()
    missing_residues = {
        f"chain{key[0]}_after_{key[1]}": len(value)
        for key, value in fixer.missingResidues.items()
    }
    if not rebuild_missing_residues:
        fixer.missingResidues = {}

    fixer.findNonstandardResidues()
    nonstandard = [str(r[0]) for r in fixer.nonstandardResidues]
    fixer.replaceNonstandardResidues()

    fixer.removeHeterogens(keepWater=False)

    fixer.findMissingAtoms()
    missing_atoms = sum(len(v) for v in fixer.missingAtoms.values())
    missing_terminals = sum(len(v) for v in fixer.missingTerminals.values())
    fixer.addMissingAtoms(seed=seed)

    with open(output_path, "w") as handle:
        PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)

    report = {
        "fixed": True,
        "missing_residue_gaps": missing_residues,
        "missing_residues_rebuilt": rebuild_missing_residues,
        "nonstandard_residues_replaced": nonstandard,
        "missing_atoms_added": int(missing_atoms),
        "missing_terminal_atoms_added": int(missing_terminals),
        "seed": seed,
    }
    logger.info(
        f"Fixed {input_path.name}: +{missing_atoms} atoms, "
        f"+{missing_terminals} terminal atoms, "
        f"{len(nonstandard)} nonstandard replaced, "
        f"{len(missing_residues)} residue gap(s) "
        f"{'rebuilt' if rebuild_missing_residues else 'left absent'}"
    )
    return report


def chain_sequence(atoms: struc.AtomArray, chain_id: str) -> tuple[list, str]:
    """
    Split one chain into per-residue atom index arrays, in file order.

    Args:
        atoms: the whole structure
        chain_id: chain to extract

    Returns:
        (list of index arrays, one-letter sequence)
    """
    from biotite.sequence import ProteinSequence

    selection = np.flatnonzero(atoms.chain_id == chain_id)
    if selection.size == 0:
        raise ValueError(
            f"chain {chain_id} not in structure; present: "
            f"{sorted(set(atoms.chain_id))}"
        )

    chain = atoms[selection]
    starts = struc.get_residue_starts(chain, add_exclusive_stop=True)

    groups, letters = [], []
    for begin, end in zip(starts[:-1], starts[1:]):
        groups.append(selection[begin:end])
        letters.append(
            ProteinSequence.convert_letter_3to1(str(chain.res_name[begin]))
        )
    return groups, "".join(letters)


def detect_chains(atoms: struc.AtomArray) -> dict:
    """
    Work out which chains are VH, VL and antigen, by numbering.

    Args:
        atoms: protein structure

    Returns:
        {"heavy": id, "light": id, "antigen": [ids], "detected": {id: role}}

    Raises:
        ValueError: if there is not exactly one heavy and one light chain, or
            no antigen. 
    """
    roles: dict[str, str] = {}
    for chain_id in sorted(set(atoms.chain_id)):
        _, sequence = chain_sequence(atoms, chain_id)
        try:
            domains = number_sequence(f"chain_{chain_id}", sequence)
        except Exception:
            roles[chain_id] = "antigen"
            continue

        if len(domains) != 1:
            raise ValueError(
                f"chain {chain_id}: ANARCI found {len(domains)} variable "
                f"domains; single-chain constructs are not supported here."
            )
        roles[chain_id] = chain_class(domains[0].get("chain")) or "antigen"

    heavy = [c for c, r in roles.items() if r == "heavy"]
    light = [c for c, r in roles.items() if r == "light"]
    antigen = [c for c, r in roles.items() if r == "antigen"]

    if len(heavy) != 1 or len(light) != 1 or not antigen:
        raise ValueError(
            f"Expected exactly one heavy and one light chain plus at least one "
            f"antigen chain; detected {roles}. Pass the chain identifiers "
            f"explicitly to resolve this."
        )

    logger.info(
        f"Detected chains: heavy={heavy[0]}, light={light[0]}, "
        f"antigen={','.join(antigen)}"
    )
    return {
        "heavy": heavy[0],
        "light": light[0],
        "antigen": antigen,
        "detected": roles,
    }


def renumber_variable_domain(
    atoms: struc.AtomArray, source_chain: str, target_chain: str, name: str
) -> dict:
    """
    Rewrite one chain's res_id/ins_code/chain_id in place to IMGT numbering.

    Args:
        atoms: the whole structure, modified in place
        source_chain: chain id in the input
        target_chain: chain id to write
        name: label for messages

    Returns:
        description of what was numbered, including the indices to keep and the
        numbering itself
    """
    groups, sequence = chain_sequence(atoms, source_chain)

    domains = number_sequence(name, sequence)
    if len(domains) != 1:
        raise ValueError(
            f"{name}: expected one variable domain, ANARCI found {len(domains)}"
        )
    numbering = [
        (p["imgt"], p["ins"], p["aa"]) for p in domains[0]["positions"]
    ]
    numbered_sequence = "".join(aa for _, _, aa in numbering)

    offset = sequence.find(numbered_sequence)
    if offset < 0:
        raise ValueError(
            f"{name}: ANARCI's numbered sequence is not a contiguous substring "
            f"of the chain, so it cannot be mapped onto the coordinates.\n"
            f"  chain:    {sequence}\n"
            f"  numbered: {numbered_sequence}"
        )

    keep = []
    for position, (imgt, insertion, _) in enumerate(numbering, start=offset):
        indices = groups[position]
        atoms.chain_id[indices] = target_chain
        atoms.res_id[indices] = imgt
        atoms.ins_code[indices] = insertion
        keep.append(indices)

    return {
        "source_chain": source_chain,
        "target_chain": target_chain,
        "residues_in_chain": len(groups),
        "residues_numbered": len(numbering),
        "trimmed_at_start": offset,
        "trimmed_at_end": len(groups) - offset - len(numbering),
        "insertion_codes": sorted({f"{i}{n}" for i, n, _ in numbering if n}),
        "first_imgt": numbering[0][0],
        "last_imgt": numbering[-1][0],
        "sequence": numbered_sequence,
        "numbering": numbering,
        "keep": np.concatenate(keep),
    }


def check_crucial(numbering: list[tuple[int, str, str]], name: str) -> dict:
    """
    Confirm the IMGT crucial residues sit at their canonical positions.

    Args:
        numbering: (imgt, insertion, residue) triples
        name: label for messages

    Returns:
        crucial position to the residue found there
    """
    found = {imgt: aa for imgt, ins, aa in numbering if not ins}

    report, wrong = {}, []
    for position, expected in IMGT_CRUCIAL.items():
        residue = found.get(position, "-")
        report[f"imgt_{position}"] = residue
        if residue not in expected:
            wrong.append(
                f"{position} is {residue!r}, expected one of {sorted(expected)}"
            )

    if wrong:
        raise ValueError(
            f"{name}: IMGT CRUCIAL are wrong, so the numbering cannot be "
            f"trusted: " + "; ".join(wrong)
        )
    return report


def cdr_map(numbering: list[tuple[int, str, str]], chain: str) -> dict:
    """
    CDR residues, sequences and lengths from an IMGT-numbered domain.

    Args:
        numbering: (imgt, insertion, residue) triples
        chain: chain identifier to label positions with

    Returns:
        per-CDR residue labels, sequence and length
    """
    result = {}
    for cdr, (low, high) in IMGT_CDR.items():
        members = [
            f"{chain}{imgt}{ins}" for imgt, ins, _ in numbering if low <= imgt <= high
        ]
        result[cdr] = {
            "residues": members,
            "length": len(members),
            "sequence": "".join(
                aa for imgt, _, aa in numbering if low <= imgt <= high
            ),
        }
    return result


#: Consecutive residues further apart than this at the CA have missing density
#: between them. A peptide-bonded CA-CA separation is about 3.8 A.
CHAIN_BREAK_CA_DISTANCE = 5.0


def chain_breaks(
    atoms: struc.AtomArray, chain_id: str, cutoff: float = CHAIN_BREAK_CA_DISTANCE
) -> list[dict]:
    """
    Find missing density geometrically, as gaps between consecutive residues.

    Args:
        atoms: IMGT-renumbered structure
        chain_id: chain to walk
        cutoff: CA-CA distance in angstrom above which density is missing

    Returns:
        one entry per break, with the residues either side and whether the gap
        falls inside a CDR
    """
    chain = atoms[(atoms.chain_id == chain_id) & (atoms.atom_name == "CA")]
    order = np.argsort(chain.res_id, kind="stable")
    chain = chain[order]

    breaks = []
    for index in range(chain.array_length() - 1):
        distance = float(np.linalg.norm(chain.coord[index + 1] - chain.coord[index]))
        if distance <= cutoff:
            continue
        before, after = int(chain.res_id[index]), int(chain.res_id[index + 1])
        in_cdr = [
            cdr
            for cdr, (low, high) in IMGT_CDR.items()
            if low <= before <= high or low <= after <= high
        ]
        breaks.append(
            {
                "chain": str(chain_id),
                "after_imgt": before,
                "before_imgt": after,
                "ca_distance_a": round(distance, 2),
                "in_cdr": in_cdr,
            }
        )
    return breaks


def transfer_b_factors(original_path: str | Path, atoms: struc.AtomArray) -> int:
    """
    Restore the B-factor column from the pre-repair structure.

    Args:
        original_path: the structure as it was before repair
        atoms: the repaired structure, modified in place

    Returns:
        how many atoms were matched
    """
    original = read_any(original_path)
    lookup = {
        (
            str(original.chain_id[i]),
            int(original.res_id[i]),
            str(original.atom_name[i]),
        ): float(original.b_factor[i])
        for i in range(original.array_length())
    }

    matched = 0
    values = np.zeros(atoms.array_length(), dtype=float)
    for i in range(atoms.array_length()):
        key = (
            str(atoms.chain_id[i]),
            int(atoms.res_id[i]),
            str(atoms.atom_name[i]),
        )
        if key in lookup:
            values[i] = lookup[key]
            matched += 1

    atoms.b_factor = values
    return matched


def contact_residues(
    atoms: struc.AtomArray,
    fv_indices: np.ndarray,
    antigen_indices: np.ndarray,
    cutoff: float = CONTACT_CUTOFF,
) -> dict:
    """
    Residues forming the antibody-antigen interface, split by region.

    Args:
        atoms: IMGT-renumbered structure
        fv_indices: atom indices of the variable domains
        antigen_indices: atom indices of the antigen
        cutoff: heavy-atom contact distance in angstrom

    Returns:
        paratope and epitope residue labels, counts, and the CDR fraction
    """
    fv, antigen = atoms[fv_indices], atoms[antigen_indices]

    cell_list = struc.CellList(antigen, cell_size=cutoff)
    contacts = cell_list.get_atoms(fv.coord, radius=cutoff)

    paratope, epitope = set(), set()
    for atom_index, neighbours in enumerate(contacts):
        hits = neighbours[neighbours >= 0]
        if hits.size == 0:
            continue
        paratope.add((str(fv.chain_id[atom_index]), int(fv.res_id[atom_index])))
        for hit in hits:
            epitope.add((str(antigen.chain_id[hit]), int(antigen.res_id[hit])))

    in_cdr = [
        (chain, number)
        for chain, number in paratope
        if any(low <= number <= high for low, high in IMGT_CDR.values())
    ]

    return {
        "paratope": sorted(f"{c}{n}" for c, n in paratope),
        "epitope": sorted(f"{c}{n}" for c, n in epitope),
        "paratope_residues": len(paratope),
        "epitope_residues": len(epitope),
        "paratope_in_cdr": len(in_cdr),
        "cdr_fraction_of_paratope": (
            round(len(in_cdr) / len(paratope), 3) if paratope else 0.0
        ),
        "contact_cutoff_a": cutoff,
    }
