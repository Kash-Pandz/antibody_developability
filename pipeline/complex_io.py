"""Normalise a starting antibody-antigen complex. Run once per target, before the pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import biotite.structure.io.pdb as pdb
import numpy as np
from loguru import logger

from pipeline.utils.structure_prep import (
    ANTIGEN_CHAIN,
    CIF_SUFFIXES,
    CONTACT_CUTOFF,
    HEAVY_CHAIN,
    LIGHT_CHAIN,
    cdr_map,
    chain_breaks,
    check_crucial,
    contact_residues,
    detect_chains,
    fix_structure,
    read_any,
    renumber_variable_domain,
    transfer_b_factors,
)

#: B-factor column meaning
CONFIDENCE_FIELD = {"predicted": "plddt", "crystal": "b_factor"}


def _default_source(path: Path) -> str:
    """mmCIF defaults to predicted, anything else to crystal."""
    return "predicted" if path.suffix.lower() in CIF_SUFFIXES else "crystal"


def ingest_complex(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    name: str | None = None,
    source: str | None = None,
    fix: bool | None = None,
    rebuild_missing_residues: bool = False,
    heavy_chain: str | None = None,
    light_chain: str | None = None,
    antigen_chains: list[str] | None = None,
    contact_cutoff: float = CONTACT_CUTOFF,
    seed: int = 42,
) -> dict:
    """
    Produce an IMGT-numbered complex and Fv from a cofolded model or a crystal.

    Args:
        input_path: mmCIF or PDB of the antibody-antigen complex
        out_dir: directory the normalised structures and report are written to
        name: output stem; defaults to the input stem
        source: "predicted" or "crystal"; controls how the B-factor column is
            labelled and whether fixing defaults on
        fix: run PDBFixer. Defaults to True for a crystal and False for a
            cofolded model, which is already complete by construction.
        rebuild_missing_residues: build absent residues as well as absent
            atoms; off by default, since a rebuilt loop is a prediction
        heavy_chain: override chain detection
        light_chain: override chain detection
        antigen_chains: override chain detection
        contact_cutoff: heavy-atom contact distance in angstrom
        seed: for PDBFixer's atom placement

    Returns:
        the report, which is also written as JSON
    """
    input_path, out_dir = Path(input_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or input_path.stem
    source = source or _default_source(input_path)
    if source not in CONFIDENCE_FIELD:
        raise ValueError(f"source must be one of {sorted(CONFIDENCE_FIELD)}")
    fix = _default_source(input_path) == "crystal" if fix is None else fix

    report: dict = {
        "input": str(input_path),
        "source": source,
        "confidence_field": CONFIDENCE_FIELD[source],
    }

    # Fix first: PDBFixer renumbers residues, so it must never run after the
    # IMGT renumbering below.
    working = input_path
    if fix:
        working = out_dir / f"{stem}_fixed.pdb"
        report["fix"] = fix_structure(
            input_path,
            working,
            rebuild_missing_residues=rebuild_missing_residues,
            seed=seed,
        )
    else:
        report["fix"] = {"fixed": False}

    atoms = read_any(working)
    if fix:
        # PDBFixer writes through OpenMM, which zeroes the temperature-factor
        # column, so the pLDDT or B-factors have to be carried back over.
        matched = transfer_b_factors(input_path, atoms)
        report["fix"]["b_factors_restored"] = matched
        report["fix"]["atoms_without_b_factor"] = atoms.array_length() - matched

    if heavy_chain and light_chain and antigen_chains:
        chains = {
            "heavy": heavy_chain,
            "light": light_chain,
            "antigen": list(antigen_chains),
            "detected": "overridden",
        }
    else:
        chains = detect_chains(atoms)
    report["chains"] = {
        "heavy": str(chains["heavy"]),
        "light": str(chains["light"]),
        "antigen": [str(c) for c in chains["antigen"]],
        "detected": (
            chains["detected"]
            if isinstance(chains["detected"], str)
            else {str(k): v for k, v in chains["detected"].items()}
        ),
    }

    heavy = renumber_variable_domain(atoms, chains["heavy"], HEAVY_CHAIN, f"{stem}_VH")
    light = renumber_variable_domain(atoms, chains["light"], LIGHT_CHAIN, f"{stem}_VL")

    heavy["crucial"] = check_crucial(heavy["numbering"], f"{stem}_VH")
    light["crucial"] = check_crucial(light["numbering"], f"{stem}_VL")

    heavy["cdrs"] = cdr_map(heavy["numbering"], HEAVY_CHAIN)
    light["cdrs"] = cdr_map(light["numbering"], LIGHT_CHAIN)

    fv_indices = np.concatenate([heavy["keep"], light["keep"]])
    antigen_indices = np.flatnonzero(np.isin(atoms.chain_id, chains["antigen"]))
    if antigen_indices.size == 0:
        raise ValueError(f"no antigen atoms for chains {chains['antigen']}")

    # Renamed so a downstream caller needs no chain arguments at all.
    atoms.chain_id[antigen_indices] = ANTIGEN_CHAIN

    report["interface"] = contact_residues(
        atoms, fv_indices, antigen_indices, contact_cutoff
    )

    breaks = chain_breaks(atoms, HEAVY_CHAIN) + chain_breaks(atoms, LIGHT_CHAIN)
    report["chain_breaks"] = breaks
    cdr_breaks = [b for b in breaks if b["in_cdr"]]
    if cdr_breaks:
        logger.warning(
            f"{stem}: missing density inside a CDR {cdr_breaks}. Those loops "
            f"cannot be scored for shape or trusted as a paratope; rerun with "
            f"--rebuild-missing-residues only if you want them modelled."
        )
    elif breaks:
        logger.info(f"{stem}: {len(breaks)} chain break(s), none in a CDR")

    confidence = CONFIDENCE_FIELD[source]
    paratope = {(c[0], int(c[1:])) for c in report["interface"]["paratope"]}
    paratope_mask = np.array(
        [
            (str(atoms.chain_id[i]), int(atoms.res_id[i])) in paratope
            for i in fv_indices
        ]
    )
    report["confidence"] = {
        f"mean_{confidence}_fv": round(float(np.mean(atoms.b_factor[fv_indices])), 2),
        f"mean_{confidence}_antigen": round(
            float(np.mean(atoms.b_factor[antigen_indices])), 2
        ),
        f"mean_{confidence}_paratope": (
            round(float(np.mean(atoms.b_factor[fv_indices][paratope_mask])), 2)
            if paratope_mask.any()
            else None
        ),
    }

    fv_path = out_dir / f"{stem}_fv_imgt.pdb"
    complex_path = out_dir / f"{stem}_complex_imgt.pdb"
    for path, indices in (
        (fv_path, fv_indices),
        (complex_path, np.concatenate([fv_indices, antigen_indices])),
    ):
        out = pdb.PDBFile()
        out.set_structure(atoms[np.sort(indices)])
        out.write(str(path))

    report["fv_pdb"] = str(fv_path)
    report["complex_pdb"] = str(complex_path)
    report["heavy_sequence"] = heavy["sequence"]
    report["light_sequence"] = light["sequence"]
    for label, domain in (("heavy", heavy), ("light", light)):
        report[label] = {
            k: v for k, v in domain.items() if k not in ("keep", "numbering")
        }

    report_path = out_dir / f"{stem}_ingestion.json"
    report_path.write_text(json.dumps(report, indent=2))
    report["report_json"] = str(report_path)

    interface = report["interface"]
    logger.info(
        f"{stem}: {interface['paratope_residues']} paratope / "
        f"{interface['epitope_residues']} epitope residues, "
        f"{interface['cdr_fraction_of_paratope']:.0%} of the paratope in CDRs"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalise an antibody-antigen complex for the pipeline."
    )
    parser.add_argument("--input", type=Path, required=True, help="mmCIF or PDB")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", default=None, help="output stem")
    parser.add_argument(
        "--source",
        choices=sorted(CONFIDENCE_FIELD),
        default=None,
        help="defaults to predicted for mmCIF, crystal otherwise",
    )
    fixing = parser.add_mutually_exclusive_group()
    fixing.add_argument("--fix", dest="fix", action="store_true", default=None)
    fixing.add_argument("--no-fix", dest="fix", action="store_false")
    parser.add_argument(
        "--rebuild-missing-residues",
        action="store_true",
        help="build missing residues too. Off by default",
    )
    parser.add_argument("--heavy-chain", default=None, help="override detection")
    parser.add_argument("--light-chain", default=None, help="override detection")
    parser.add_argument(
        "--antigen-chains", default=None, help="comma-separated; override detection"
    )
    parser.add_argument("--contact-cutoff", type=float, default=CONTACT_CUTOFF)
    args = parser.parse_args()

    report = ingest_complex(
        args.input,
        args.out_dir,
        name=args.name,
        source=args.source,
        fix=args.fix,
        rebuild_missing_residues=args.rebuild_missing_residues,
        heavy_chain=args.heavy_chain,
        light_chain=args.light_chain,
        antigen_chains=(
            [c.strip() for c in args.antigen_chains.split(",") if c.strip()]
            if args.antigen_chains
            else None
        ),
        contact_cutoff=args.contact_cutoff,
    )

    print(f"\nsource     {report['source']}  (B-factor column = {report['confidence_field']})")
    print(f"chains     {report['chains']['detected']}")
    for label in ("heavy", "light"):
        domain = report[label]
        print(
            f"{label:<10} {domain['source_chain']} -> {domain['target_chain']}  "
            f"IMGT {domain['first_imgt']}-{domain['last_imgt']}  "
            f"{domain['residues_numbered']}/{domain['residues_in_chain']} numbered  "
            f"insertions: {domain['insertion_codes'] or 'none'}"
        )
        for cdr, info in domain["cdrs"].items():
            print(f"           {cdr} len {info['length']:>2}  {info['sequence']}")
    interface = report["interface"]
    print(
        f"interface  {interface['paratope_residues']} paratope / "
        f"{interface['epitope_residues']} epitope, "
        f"{interface['cdr_fraction_of_paratope']:.0%} of paratope in CDRs"
    )
    breaks = report["chain_breaks"]
    print(f"breaks     {len(breaks)} chain break(s)"
          + (f", IN CDR: {[b['in_cdr'] for b in breaks if b['in_cdr']]}" if any(b["in_cdr"] for b in breaks) else ""))
    print(f"confidence {report['confidence']}")
    print(f"\nwrote {report['complex_pdb']}\n      {report['fv_pdb']}\n      {report['report_json']}")


if __name__ == "__main__":
    main()
