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
from loguru import logger

from pipeline.imgt import IMGT_CDR

#: Zenodo record holding the published AbMPNN weights, CC-BY-4.0. Recorded so
#: the file can be re-fetched and verified rather than trusted:
#:   curl -L -o models/abmpnn.pt \
#:     "https://zenodo.org/records/8164693/files/abmpnn.pt?download=1"
ABMPNN_DOI = "10.5281/zenodo.8164693"
ABMPNN_SHA256 = "fd41b40ee0f51974d73e1acb754cd8acaa36b3327543d5d28bcf4aa4e07b4a1b"

#: Default weights location, relative to the project root. Overridden by the
#: ``ABMPNN_WEIGHTS`` environment variable or the ``model_path`` argument.
DEFAULT_WEIGHTS = Path(__file__).parent / "models" / "abmpnn.pt"

#: Environment variables naming the weights and the ProteinMPNN-compatible
#: inference code, so neither is pinned to one machine's layout.
WEIGHTS_ENV_VAR = "ABMPNN_WEIGHTS"
CODE_ENV_VAR = "LIGANDMPNN_DIR"

#: Heavy and light arrive as one record joined by this. Pinned on the command
#: line rather than relied on as a default.
CHAIN_SEPARATOR = ":"

#: LigandMPNN's per-sequence confidence, from the FASTA description. Higher is
#: better, which is the opposite of AntiFold's score.
_CONFIDENCE = re.compile(r"\boverall_confidence=(-?[\d.]+)")

#: Present only on sampled records. The first record in the file is the input
#: sequence and carries no ``id=``, so this is how the input is told apart
#: from the designs rather than by assuming it comes first.
_DESIGN_ID = re.compile(r"\bid=(\d+)")


def _resolve_weights(model_path: str | Path | None) -> Path:
    """
    Locate the AbMPNN checkpoint.

    Args:
        model_path: explicit path, or None to fall back to the environment
            variable and then the in-project default

    Returns:
        path to the checkpoint

    Raises:
        FileNotFoundError: with the Zenodo DOI, since the weights are a
            separate download and this is the most likely first-run failure
    """
    candidate = Path(
        model_path or os.environ.get(WEIGHTS_ENV_VAR) or DEFAULT_WEIGHTS
    )
    if not candidate.is_file():
        raise FileNotFoundError(
            f"AbMPNN weights not found at {candidate}. Download them from "
            f"Zenodo ({ABMPNN_DOI}, CC-BY-4.0) to that path, or set "
            f"${WEIGHTS_ENV_VAR}. Expected sha256 {ABMPNN_SHA256}."
        )
    return candidate


def _resolve_code_dir(code_dir: str | Path | None) -> Path:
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
            f"No run.py in {candidate}. AbMPNN ships weights but no inference "
            f"code, so it needs a ProteinMPNN-compatible checkout "
            f"(https://github.com/dauparas/LigandMPNN). Clone it and set "
            f"${CODE_ENV_VAR}."
        )
    return candidate


def redesigned_positions(
    pdb_path: str | Path,
    regions: list[str] | None = None,
    heavy_chain: str = "H",
    light_chain: str = "L",
) -> list[str]:
    """
    Resolve region names to the ``chain + IMGT number`` strings run.py expects.

    Args:
        pdb_path: IMGT-numbered structure
        regions: region names, defaulting to all three CDRs on both chains
        heavy_chain: heavy chain identifier in the structure
        light_chain: light chain identifier in the structure

    Returns:
        position strings, in structure order

    Raises:
        ValueError: on an unrecognised region name, rather than silently
            redesigning nothing
    """
    regions = list(regions) if regions else list(IMGT_CDR)

    wanted: list[tuple[str, tuple[int, int]]] = []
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
        wanted.extend((chain, IMGT_CDR[key]) for chain in chains)

    structure = pdb.get_structure(pdb.PDBFile.read(str(pdb_path)), model=1)
    starts = struc.get_residue_starts(structure)

    positions = []
    for start in starts:
        chain_id = str(structure.chain_id[start])
        number = int(structure.res_id[start])
        if any(
            chain_id == chain and low <= number <= high
            for chain, (low, high) in wanted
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
    Read a FASTA into (description, sequence) pairs, without Biopython.

    Args:
        path: FASTA file

    Returns:
        pairs in file order
    """
    records: list[tuple[str, str]] = []
    description: str | None = None
    chunks: list[str] = []

    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if description is not None:
                records.append((description, "".join(chunks)))
            description, chunks = line[1:].strip(), []
        elif line.strip():
            chunks.append(line.strip())

    if description is not None:
        records.append((description, "".join(chunks)))
    return records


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
        model_path: AbMPNN checkpoint; see :func:`_resolve_weights`
        code_dir: ProteinMPNN-compatible checkout; see :func:`_resolve_code_dir`

    Returns:
        one dict per sampled sequence, with heavy_sequence, light_sequence,
        score (confidence, higher is better) and mutations (an exact count
        against the input, as a string)

    Raises:
        RuntimeError: if run.py fails, or produces no FASTA, or returns a
            single unpaired chain
    """
    if num_seqs < 1:
        logger.warning("num_seqs < 1, so no candidates were requested.")
        return []

    pdb_path = Path(pdb_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = _resolve_weights(model_path)
    code = _resolve_code_dir(code_dir)

    absolute_pdb = pdb_path.resolve()
    absolute_out = out_dir.resolve()
    absolute_weights = weights.resolve()
    positions = redesigned_positions(pdb_path, regions, heavy_chain, light_chain)

    per_batch = batch_size or num_seqs
    batches = math.ceil(num_seqs / per_batch)

    command = [
        sys.executable,
        str(code / "run.py"),
        "--model_type", "protein_mpnn",
        "--checkpoint_protein_mpnn", str(absolute_weights),
        "--pdb_path", str(absolute_pdb),
        "--out_folder", str(absolute_out),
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

    records = _read_fasta(fasta_path)

    parent_sequence: str | None = None
    designs: list[tuple[str, float | None]] = []
    for description, sequence in records:
        confidence, design_id = _parse_description(description)
        if design_id is None:
            parent_sequence = sequence
        else:
            designs.append((sequence, confidence))

    if parent_sequence is None:
        raise RuntimeError(
            f"AbMPNN's FASTA for {pdb_path.name} has no input record, so the "
            f"mutation count has nothing to compare against."
        )

    candidates = []
    for sequence, confidence in designs[:num_seqs]:
        if CHAIN_SEPARATOR not in sequence:
            raise RuntimeError(
                f"AbMPNN returned a single chain for {pdb_path.name}; this "
                f"pipeline scores paired Fvs, not nanobodies."
            )

        heavy_sequence, light_sequence = sequence.split(CHAIN_SEPARATOR)
        mutations = sum(
            1
            for designed, original in zip(sequence, parent_sequence)
            if designed != original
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
