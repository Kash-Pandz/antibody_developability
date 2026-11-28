from anarci import anarci


def number_sequence(name: str, sequence: str) -> list[dict]:
    """
    IMGT numbering of a sequence with ANARCI.

    Returns:
        list of domain dicts
    """
    numbered, details, _ = anarci([(name, sequence.strip().upper())], scheme="imgt", output=False)

    if not numbered[0]:
        raise ValueError(f"ANARCI could not number {name}")

    domains = []
    for domain_idx, (numbering, _, _) in enumerate(numbered[0]):
        chain_type = details[0][domain_idx]["chain_type"]
        domains.append(
            {
                "id": name,
                "chain": chain_type,
                "domain_idx": domain_idx,
                "positions": [
                    {"aa": aa, "imgt": position, "ins": insertion.strip()}
                    for (position, insertion), aa in numbering
                    if aa != "-"
                ],
            }
        )
    return domains


def number_fv(name: str, heavy_sequence: str, light_sequence: str) -> list[dict]:
    """
    IMGT numbering for both chains of an Fv.

    Returns:
        list of domain dicts
    """
    return number_sequence(name, heavy_sequence) + number_sequence(name, light_sequence)
