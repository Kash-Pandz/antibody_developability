from functools import lru_cache
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import numpy as np
from loguru import logger

# Chain identifiers ABodyBuilder2 writes.
FV_HEAVY_CHAIN = "H"
FV_LIGHT_CHAIN = "L"


def read_structure(path: Path) -> struc.AtomArray:
    """
    Read the first model of a PDB file, keeping protein atoms only.

    Waters, ions and glycans are dropped: they are not part of the superposition
    and tmol does not need them to score the interface.
    """
    array = pdb.PDBFile.read(str(path)).get_structure(model=1)
    return array[struc.filter_amino_acids(array) & (array.element != "H")]


def ordered_chains(array: struc.AtomArray, chains: list[str]) -> struc.AtomArray:
    """
    Concatenate the given chains in the order listed.

    Returns:
        AtomArray holding those chains in that order
    """
    pieces = [array[array.chain_id == chain] for chain in chains]
    for chain, piece in zip(chains, pieces):
        if piece.array_length() == 0:
            raise ValueError(f"Chain {chain} is absent or has no protein atoms")
    return sum(pieces[1:], pieces[0])


# Cached because the parent is re-grafted as the reference for every grafted
# candidate, and the superposition does not depend on which candidate asked.
@lru_cache(maxsize=8)
def graft_fv_onto_complex(
    fv_path: Path,
    complex_path: Path,
    heavy_chain: str,
    light_chain: str,
    antigen_chains: str,
    output_path: Path,
) -> Path:
    """
    Place a predicted Fv into the reference complex's frame and write the result.

    Args:
        fv_path: predicted Fv, with ABodyBuilder2's H and L chains
        complex_path: reference antibody-antigen complex
        heavy_chain: heavy chain identifier within the complex
        light_chain: light chain identifier within the complex
        antigen_chains: antigen chain identifiers within the complex

    Returns:
        the path written
    """
    fv = read_structure(fv_path)
    reference = read_structure(complex_path)

    mobile = ordered_chains(fv, [FV_HEAVY_CHAIN, FV_LIGHT_CHAIN])
    fixed = ordered_chains(reference, [heavy_chain, light_chain])

    transform, fixed_anchors, mobile_anchors = struc.superimpose_homologs(fixed, mobile)
    grafted = transform.apply(mobile)

    # Rename to the complex's own chain identifiers so the grafted file can be
    # loaded with the same chain arguments as the reference complex.
    grafted.chain_id = np.where(
        grafted.chain_id == FV_HEAVY_CHAIN, heavy_chain, light_chain
    )

    antigen = ordered_chains(reference, list(antigen_chains))
    combined = grafted + antigen

    rmsd = struc.rmsd(fixed.coord[fixed_anchors], grafted.coord[mobile_anchors])
    logger.info(
        f"Grafted {fv_path.name} onto {complex_path.name} over "
        f"{len(fixed_anchors)} anchor atoms, RMSD {float(rmsd):.2f} A"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = pdb.PDBFile()
    out.set_structure(combined)
    out.write(str(output_path))
    return output_path
