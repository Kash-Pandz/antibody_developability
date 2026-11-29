"""
CDR redesign with AbMPNN.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
from Bio import SeqIO
from loguru import logger

from pipeline.imgt import IMGT_CDR


#: Default weights location
DEFAULT_WEIGHTS = Path(__file__).parent / "models" / "abmpnn.pt"

# Environment variables naming the weights and the ProteinMPNN-compatible inference code
WEIGHTS_ENV_VAR = "ABMPNN_WEIGHTS"
CODE_ENV_VAR = "LIGANDMPNN_DIR"

# Heavy and light chain separation
CHAIN_SEPARATOR = ":"

# LigandMPNN's per-sequence confidence, from the FASTA file description.
_CONFIDENCE = re.compile(r"\boverall_confidence=(-?[\d.]+)")

# Present only on sampled records. The first record in the file is the input
# sequence and carries no ``id=``, hence acts as differentiator between 
# sampled and input.
_DESIGN_ID = re.compile(r"\bid=(\d+)")



def _get_weights(model_path: str | Path | None) -> Path:
    """
    Locate the AbMPNN checkpoint.

    Args:
        model_path: explicit path, or None to fall back to the environment
            variable and then the in-project default

    Returns:
        path to the checkpoint

    Raises:
        FileNotFoundError: See README, since weights are a separate download.
    """
    candidate = Path(
        model_path or os.environ.get(WEIGHTS_ENV_VAR) or DEFAULT_WEIGHTS
    )
    if not candidate.is_file():
        raise FileNotFoundError(
            f"AbMPNN weights not found at {candidate}. See Setup in the "
            f"README for the download, or set ${WEIGHTS_ENV_VAR}."
        )
    return candidate


def _get_code_dir(code_dir: str | Path | None) -> Path:
    """
    Locate a ProteinMPNN-compatible ``run.py``.

    Args:
        code_dir: explicit directory, or None to fall back to
            ``$LIGANDMPNN_DIR`` and then ``~/LigandMPNN``

    Returns:
        directory containing ``run.py``

    Raises:
        FileNotFoundError: if no ``run.py`` is there
    """
    candidate = Path(
        code_dir
        or os.environ.get(CODE_ENV_VAR)
        or (Path.home() / "LigandMPNN")
    )
    if not (candidate / "run.py").is_file():
        raise FileNotFoundError(
            f"No run.py in {candidate}.  Clone LigandMPNN "
            f"(https://github.com/dauparas/LigandMPNN) and set "
            f"${CODE_ENV_VAR}; see Setup in the README."
        )
    return candidate


def redesigned_positions(
    pdb_path: str | Path,
    regions: list[str] | None = None,
    heavy_chain: str = "H",
    light_chain: str = "L",
) -> list[str]:
    """
    Get region names to the ``chain + IMGT number`` strings run.py expects.

    Args:
        pdb_path: IMGT-numbered structure
        regions: region names, defaulting to all three CDRs on both chains
        heavy_chain: heavy chain identifier in the structure
        light_chain: light chain identifier in the structure

    Returns:
        position strings, in structure order

    Raises:
        ValueError: unrecognised region name.
    """
    regions = list(regions) if regions else list(IMGT_CDR)

    required: list[tuple[str, tuple[int, int]]] = []
    for region in regions:
        suffix = region.upper().removeprefix("CDR")
        number = suffix.lstrip("HL")
        key = f"CDR{number}"
        if key not in IMGT_CDR:
            raise ValueError(
                f"Unrecognised region {region!r}; expected one of "
                f"{sorted(IMGT_CDR)} optionally chain-scoped as CDRH1/CDRL1."
            )

        scope = suffix[: len(suffix) - len(number)].upper()
        chains = (
            [heavy_chain]
            if scope == "H"
            else [light_chain]
            if scope == "L"
            else [heavy_chain, light_chain]
        )
        required.extend((chain, IMGT_CDR[key]) for chain in chains)

    structure = pdb.get_structure(pdb.PDBFile.read(str(pdb_path)), model=1)
    starts = struc.get_residue_starts(structure)

    positions = []
    for start in starts:
        chain_id = str(structure.chain_id[start])
        number = int(structure.res_id[start])
        if any(
            chain_id == chain and low <= number <= high
            for chain, (low, high) in required
        ):
            positions.append(f"{chain_id}{number}")

    if not positions:
        raise ValueError(
            f"Regions {regions} selected no positions present in "
            f"{Path(pdb_path).name}. Check the chain identifiers "
            f"({heavy_chain!r}, {light_chain!r}) and that it is IMGT-numbered."
        )
    return positions


def _parse_description(description: str) -> tuple[float | None, int | None]:
    """
    Pull the confidence and design id out of a LigandMPNN FASTA description.

    Args:
        description: the FASTA header after the ``>``

    Returns:
        (confidence, design id). The id is None for the input record, which is
        how it is identified.
    """
    confidence = _CONFIDENCE.search(description)
    design_id = _DESIGN_ID.search(description)
    return (
        float(confidence.group(1)) if confidence else None,
        int(design_id.group(1)) if design_id else None,
    )


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    """
    Read a FASTA into (description, sequence) pairs.

    Args:
        path: FASTA file

    Returns:
        pairs in file order
    """
    return [
        (record.description, str(record.seq))
        for record in SeqIO.parse(path, "fasta")
    ]


def run_abmpnn(
    pdb_path: Path | str,
    out_dir: Path | str,
    num_seqs: int = 20,
    sampling_temp: float = 0.2,
    seed: int = 42,
    regions: list[str] | None = None,
    heavy_chain: str = "H",
    light_chain: str = "L",
    batch_size: int | None = None,
    model_path: str | None = None,
    code_dir: str | None = None,
) -> list[dict]:
    """
    Sample sequences from AbMPNN, redesigning the given regions.

    Args:
        pdb_path: IMGT-numbered Fv, chains named by heavy_chain/light_chain
        out_dir: directory run.py writes its FASTA and backbones to
        num_seqs: sequences to sample
        sampling_temp: sampling temperature
        seed: random seed, by run.py
        regions: IMGT region names to redesign
        heavy_chain: heavy chain identifier in the structure
        light_chain: light chain identifier in the structure
        batch_size: sequences per batch; defaults to all of them in one batch.
            Lower it if the GPU runs out of memory.
        model_path: AbMPNN checkpoint; see :func:`_get_weights`
        code_dir: ProteinMPNN-compatible checkout; see :func:`_get_code_dir`

    Returns:
        one dictionary per sampled sequence, with heavy_sequence, light_sequence,
        score (confidence, higher is better) and mutations (an exact count
        against the input, as a string)

    Raises:
        RuntimeError: if run.py fails, or produces no FASTA, or returns a
            single unpaired chain
    """
    if num_seqs < 1:
        logger.warning("num_seqs < 1, no candidates were requested.")
        return []

    pdb_path = Path(pdb_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = _get_weights(model_path)
    code = _get_code_dir(code_dir)

    positions = redesigned_positions(pdb_path, regions, heavy_chain, light_chain)

    per_batch = batch_size or num_seqs
    batches = math.ceil(num_seqs / per_batch)

    command = [
        sys.executable,
        str(code / "run.py"),
        "--model_type", "protein_mpnn",
        "--checkpoint_protein_mpnn", str(weights.resolve()),
        "--pdb_path", str(pdb_path.resolve()),
        "--out_folder", str(out_dir.resolve()),
        "--redesigned_residues", " ".join(positions),
        "--temperature", str(float(sampling_temp)),
        "--seed", str(int(seed)),
        "--batch_size", str(per_batch),
        "--number_of_batches", str(batches),
        "--fasta_seq_separation", CHAIN_SEPARATOR,
    ]

    completed = subprocess.run(
        command, cwd=code, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"AbMPNN failed on {pdb_path.name} (exit {completed.returncode}).\n"
            f"{completed.stderr.strip()[-2000:]}"
        )

    fasta_path = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fasta_path.is_file():
        raise RuntimeError(
            f"AbMPNN wrote no FASTA for {pdb_path.name}. Expected "
            f"{fasta_path}.\n{completed.stdout.strip()[-2000:]}"
        )

    parsed = [
        (sequence, *_parse_description(description))
        for description, sequence in _read_fasta(fasta_path)
    ]
    parent_sequence = next(
        (sequence for sequence, _, design_id in parsed if design_id is None),
        None,
    )
    designs = [
        (sequence, confidence)
        for sequence, confidence, design_id in parsed
        if design_id is not None
    ]

    if parent_sequence is None:
        raise RuntimeError(
            f"AbMPNN FASTA file for {pdb_path.name} has no input record "
            f"mutation count has nothing to compare against"
        )

    candidates = []
    for sequence, confidence in designs[:num_seqs]:
        if CHAIN_SEPARATOR not in sequence:
            raise RuntimeError(
                f"AbMPNN returned a single chain for {pdb_path.name}; this "
                f"pipeline scores paired Fvs."
            )

        heavy_sequence, light_sequence = sequence.split(CHAIN_SEPARATOR)
        mutations = sum(
            designed != original
            for designed, original in zip(sequence, parent_sequence)
        )
        candidates.append(
            {
                "heavy_sequence": heavy_sequence,
                "light_sequence": light_sequence,
                "score": confidence,
                "mutations": str(mutations),
            }
        )

    logger.info(
        f"AbMPNN sampled {len(candidates)} sequence(s) from {pdb_path.name} "
        f"over {len(positions)} positions at T={sampling_temp}, seed {seed}."
    )
    return candidates
