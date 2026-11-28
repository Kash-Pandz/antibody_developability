"""
Fv prediction with ABodyBuilder2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

HEAVY_CHAIN = "H"
LIGHT_CHAIN = "L"


def predict_fv(heavy_seq: str, light_seq: str, output_path: Path) -> Path:
    """
    Predict an Fv structure, IMGT-numbered with chains H and L.

    Args:
        heavy_seq: heavy chain V domain, with nothing either side of it
        light_seq: light chain V domain

    Returns:
        output_path
    """
    from ImmuneBuilder import ABodyBuilder2

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictor = ABodyBuilder2()
    antibody = predictor.predict(
        {
            HEAVY_CHAIN: heavy_seq.strip().upper(),
            LIGHT_CHAIN: light_seq.strip().upper(),
        }
    )
    antibody.save(str(output_path))

    logger.debug(f"Predicted {output_path.name}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict an antibody Fv structure with ABodyBuilder2."
    )
    parser.add_argument("--heavy", required=True, help="Heavy chain (VH) amino acid sequence")
    parser.add_argument("--light", required=True, help="Light chain (VL) amino acid sequence")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("target_antibody_fv.pdb"),
        help="Output PDB file path (default: target_antibody_fv.pdb)",
    )
    args = parser.parse_args()

    saved_path = predict_fv(args.heavy, args.light, args.output)
    print(f"Saved predicted structure to: {saved_path}")


if __name__ == "__main__":
    main()
