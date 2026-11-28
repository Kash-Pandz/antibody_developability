import typing as t
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from biotite.sequence import ProteinSequence
from loguru import logger

import tmol.ops as ops
from tmol import (
    PackerPalette,
    PackerTask,
    ParameterDatabase,
    beta2016_score_function,
    pack_rotamers,
    pose_stack_from_file,
)
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)
from tmol.pose import residue_label


# Distance the antigen is translated by to build the unbound state. Every term in
# beta2016 is short-ranged or one-body, so this reproduces the interaction energy
# to within 0.02 REU of ops.calculate_block_pair_ddg on the parent complex.
SEPARATION_DISTANCE = 1000.0


@dataclass
class ComplexContext:
    """A prepared antibody-antigen complex, ready for repeated scoring."""

    pose: t.Any
    sfxn: t.Any
    database: t.Any
    antibody_mask: torch.Tensor
    antigen_mask: torch.Tensor
    centroids: torch.Tensor
    heavy_blocks: list[int]
    light_blocks: list[int]
    heavy_mask: torch.Tensor
    light_mask: torch.Tensor
    antigen_atom_mask: torch.Tensor
    interface_mask: torch.Tensor


def chain_blocks(pose, chain: str) -> list[tuple[int, str]]:
    """
    List the blocks of a chain in order.

    Returns:
        list of (block_index, three_letter_code)
    """
    blocks = []
    for block in range(pose.max_n_blocks):
        label = residue_label(pose, 0, block)
        if label and label.split()[0] == chain:
            blocks.append((block, label.split()[2]))
    return blocks


def map_variable_domain(pose, chain: str, sequence: str) -> list[int]:
    """
    Map each position of a variable domain sequence onto a block of the complex.

    Args:
        chain: chain identifier in the complex
        sequence: the variable domain sequence, which must be a prefix of the chain

    Returns:
        list of block indices, one per residue of the sequence
    """
    blocks = chain_blocks(pose, chain)
    chain_sequence = "".join(
        ProteinSequence.convert_letter_3to1(name3) for _, name3 in blocks
    )

    if not chain_sequence.startswith(sequence):
        raise ValueError(
            f"Chain {chain} of the complex does not start with the supplied "
            f"variable domain sequence. Chain starts {chain_sequence[:40]}..., "
            f"sequence starts {sequence[:40]}..."
        )

    return [block for block, _ in blocks[: len(sequence)]]


def blocks_to_mask(template: torch.Tensor, blocks: list[int]) -> torch.Tensor:
    """
    Build a block mask over the pose from a list of block indices.

    Args:
        template: any mask of the right shape, used for shape and device

    Returns:
        boolean mask shaped like the template
    """
    mask = torch.zeros_like(template)
    for block in blocks:
        mask[0, block] = True
    return mask


def interface_blocks(
    centroids: torch.Tensor,
    antibody_mask: torch.Tensor,
    antigen_mask: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    """
    Blocks on either side of the antibody-antigen boundary that lie within radius
    of the other partner.

    Args:
        radius: centroid-to-centroid distance in Angstrom

    Returns:
        boolean block mask
    """
    distances = torch.cdist(centroids[0], centroids[0])
    antibody_side = (
        distances[:, antigen_mask[0]].min(dim=1).values <= radius
    ) & antibody_mask[0]
    antigen_side = (
        distances[:, antibody_mask[0]].min(dim=1).values <= radius
    ) & antigen_mask[0]
    return (antibody_side | antigen_side).unsqueeze(0)


@lru_cache(maxsize=4)
def load_complex(
    structure_path: Path,
    heavy_chain: str,
    light_chain: str,
    antigen_chains: str,
    heavy_sequence: str,
    light_sequence: str,
    device: str,
    interface_radius: float = 10.0,
) -> ComplexContext:
    """Load the complex once and cache it; every candidate is scored against it."""
    torch_device = torch.device(device)
    pose = pose_stack_from_file(str(structure_path), torch_device)
    sfxn = beta2016_score_function(torch_device)

    antibody_mask = ops.get_chain_mask(pose, heavy_chain) | ops.get_chain_mask(
        pose, light_chain
    )
    antigen_mask = ops.get_chain_mask(pose, antigen_chains[0])
    for chain in antigen_chains[1:]:
        antigen_mask = antigen_mask | ops.get_chain_mask(pose, chain)

    centroids, _ = ops.compute_block_centroids_and_furthest_dist(pose)

    heavy_blocks = map_variable_domain(pose, heavy_chain, heavy_sequence)
    light_blocks = map_variable_domain(pose, light_chain, light_sequence)

    context = ComplexContext(
        pose=pose,
        sfxn=sfxn,
        database=ParameterDatabase.get_default(),
        antibody_mask=antibody_mask,
        antigen_mask=antigen_mask,
        centroids=centroids,
        heavy_blocks=heavy_blocks,
        light_blocks=light_blocks,
        heavy_mask=blocks_to_mask(antibody_mask, heavy_blocks),
        light_mask=blocks_to_mask(antibody_mask, light_blocks),
        antigen_atom_mask=ops.res_mask_to_coord_mask(pose, antigen_mask),
        interface_mask=interface_blocks(
            centroids, antibody_mask, antigen_mask, interface_radius
        ),
    )
    logger.info(
        f"Loaded complex {structure_path.name} on {device}: "
        f"{int(antibody_mask.sum())} antibody and {int(antigen_mask.sum())} antigen residues."
    )
    return context


def interface_score(
    context: ComplexContext,
    mutations: dict[int, str],
    repack_radius: float,
    seed: int,
) -> float:
    """
    Repack a shell around the given sites, then score the antibody-antigen interface.

    Args:
        mutations: block index -> three letter code; values are ignored for the baseline
        repack_radius: centroid distance in Angstrom defining the repacked shell

    Returns:
        interface score in Rosetta energy units
    """
    if not mutations:
        # Nothing to thread in, so there is no shell to repack; score as loaded.
        return float(
            ops.calculate_block_pair_ddg(
                context.pose,
                context.antibody_mask,
                context.antigen_mask,
                sfxn=context.sfxn,
                minimize=True,
            ).sum()
        )

    _, shell_mask = mutation_shell(context, mutations, repack_radius)
    packed = repack(context, context.pose, mutations, shell_mask, seed)
    score = ops.calculate_block_pair_ddg(
        packed,
        context.antibody_mask,
        context.antigen_mask,
        sfxn=context.sfxn,
        minimize=True,
    )
    return float(score.sum())


def repacked_interface_score(context: ComplexContext, seed: int = 0) -> float:
    """
    Score the interface of a complex that already carries the candidate's sequence.

    Returns:
        interface score in Rosetta energy units
    """
    packed = repack(context, context.pose, {}, context.interface_mask, seed)
    score = ops.calculate_block_pair_ddg(
        packed,
        context.antibody_mask,
        context.antigen_mask,
        sfxn=context.sfxn,
        minimize=True,
    )
    return float(score.sum())


def mutation_shell(
    context: ComplexContext, mutations: dict[int, str], repack_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The mutated blocks and the shell of blocks around them.

    Args:
        mutations: block index -> three letter code
        repack_radius: centroid distance in Angstrom

    Returns:
        (site mask, shell mask); the shell excludes the sites themselves
    """
    site_mask = blocks_to_mask(context.antibody_mask, list(mutations))
    if not mutations:
        # No sites, so no shell; cdist against an empty selection has no minimum.
        return site_mask, torch.zeros_like(site_mask)

    distances = (
        torch.cdist(context.centroids[0], context.centroids[0][site_mask[0]])
        .min(dim=1)
        .values
    )
    shell_mask = (distances <= repack_radius).unsqueeze(0) & ~site_mask
    return site_mask, shell_mask


def repack(
    context: ComplexContext,
    pose: t.Any,
    mutations: dict[int, str],
    repack_mask: torch.Tensor,
    seed: int,
) -> t.Any:
    """
    Thread the mutations onto a pose and repack the given blocks around them.

    Args:
        pose: the pose to pack, which need not be the context's own
        mutations: block index -> three letter code; a value of None repacks the
            site without mutating it, giving the matched baseline
        repack_mask: blocks to repack, excluding the mutation sites

    Returns:
        the packed pose
    """
    site_mask = blocks_to_mask(context.antibody_mask, list(mutations))

    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking(repack_mask)
    for block, name3 in mutations.items():
        block_mask = blocks_to_mask(context.antibody_mask, [block])
        if name3 is None:
            task.restrict_to_repacking(block_mask)
        else:
            task.restrict_absent_name3s([name3], block_mask)
    task.disable_packing_by_block_mask(~(site_mask | repack_mask))

    task.add_conformer_sampler(
        create_dunbrack_sampler_from_database(context.database, pose.coords.device)
    )
    task.add_conformer_sampler(FixedAAChiSampler())
    task.add_conformer_sampler(IncludeCurrentSampler())

    return pack_rotamers(pose, context.sfxn, task, seed=seed)


def total_energy(context: ComplexContext, pose: t.Any) -> float:
    """
    Total weighted energy of a whole pose.

    Returns:
        energy in Rosetta energy units
    """
    module = context.sfxn.render_whole_pose_scoring_module(pose)
    return float(module(pose.coords).sum())


def vh_vl_interface_score(context: ComplexContext, pose: t.Any) -> float:
    """
    Score the VH-VL interface, the same quantity ab-characterisation gates on with
    its antibody-only Rosetta run.

    Returns:
        interface score in Rosetta energy units; negative is favourable
    """
    score = ops.calculate_block_pair_ddg(
        pose,
        context.heavy_mask,
        context.light_mask,
        sfxn=context.sfxn,
        minimize=True,
    )
    return float(score.sum())


def separated_state_energies(
    context: ComplexContext,
    mutations: dict[int, str],
    repack_radius: float,
    seed: int,
) -> tuple[float, float, t.Any]:
    """
    Total energy of the bound and unbound states, both repacked over the same blocks.

    Args:
        mutations: block index -> three letter code; None values give the baseline

    Returns:
        (bound total, unbound total, repacked bound pose); the pose is returned so
        that the VH-VL interface can be scored on it without repacking again
    """
    _, shell_mask = mutation_shell(context, mutations, repack_radius)
    pack_mask = (shell_mask | context.interface_mask) & ~blocks_to_mask(
        context.antibody_mask, list(mutations)
    )

    bound = repack(context, context.pose, mutations, pack_mask, seed)

    unbound_pose = context.pose.clone_sharing_topology()
    unbound_pose.coords[context.antigen_atom_mask] += torch.tensor(
        [SEPARATION_DISTANCE, 0.0, 0.0], device=unbound_pose.coords.device
    )
    unbound = repack(context, unbound_pose, mutations, pack_mask, seed)

    return total_energy(context, bound), total_energy(context, unbound), bound
