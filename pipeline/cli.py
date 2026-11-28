from pathlib import Path

import typer

from pipeline.pipeline_orchestration import RunConfig, pipeline

app = typer.Typer(
    name="antibody-developability-pipeline",
    add_completion=False,
)


@app.command()
def run_pipeline(
    heavy: str = typer.Option(..., help='Parent heavy chain (VH) amino acid sequence.'),
    light: str = typer.Option(..., help='Parent light chain (VL) amino acid sequence.'),
    output_dir: str = typer.Option("./developability_output", help='Directory to which output files are written.'),
    num_seqs: int = typer.Option(20, help='How many sequences AbMPNN should sample.'),
    sampling_temp: float = typer.Option(0.2, help='AbMPNN sampling temperature.'),
    seed: int = typer.Option(42, help='Random seed for AbMPNN sampling.'),
    regions: list[str] = typer.Option(["CDR1", "CDR2", "CDR3"], help='Regions to redesign. Chain-scoped by spelling: '
                                                                     'CDRH3 is heavy only, CDRL3 light only, CDR3 both.'),
    abmpnn_weights: str = typer.Option(None, help='AbMPNN checkpoint. Defaults to $ABMPNN_WEIGHTS, then '
                                                  'models/abmpnn.pt. Published on Zenodo (10.5281/zenodo.8164693).'),
    proteinmpnn_dir: str = typer.Option(None, help='Directory holding a ProteinMPNN-compatible run.py (e.g. a '
                                                   'LigandMPNN checkout). AbMPNN publishes weights but no inference '
                                                   'code. Defaults to $LIGANDMPNN_DIR, then ~/LigandMPNN.'),
    design_batch_size: int = typer.Option(None, help='Sequences per AbMPNN batch. Defaults to all in one batch; '
                                                     'lower it if the GPU runs out of memory.'),
    dq_liabilities: list[str] = typer.Option(["unpaired_Cys", "glycosylation"],
                                             help='Liability types that disqualify a candidate.'),
    discard_red_tap: bool = typer.Option(False, help='Discard candidates with a red TAP flag. Not recommended: red '
                                                     'marks a statistical outlier against clinical-stage antibodies '
                                                     'rather than a defect, and two of the five bands are two-sided, '
                                                     'so red can mean less hydrophobic surface than usual.'),
    sap_radius: float = typer.Option(5.0, help='Neighbourhood radius in Angstrom for the SAP calculation.'),
    formulation_ph: float = typer.Option(6.0, help='Formulation pH, used for sequence net charge, the VH/VL charge '
                                                   'asymmetry.'),
    complex_structure: str = typer.Option(None, help='PDB of the parent bound to its antigen. If given, binding is scored.'),
    heavy_chain_in_complex: str = typer.Option("H", help='Heavy chain identifier within the complex. The default '
                                                        'matches pipeline.ingest_complex output; override it for a '
                                                        'raw crystal or cofolded model.'),
    light_chain_in_complex: str = typer.Option("L", help='Light chain identifier within the complex.'),
    antigen_chains: str = typer.Option("A", help='Antigen chain identifiers within the complex.'),
    repack_radius: float = typer.Option(10.0, help='Radius in Angstrom of the shell repacked around each mutation.'),
    binding_seeds: int = typer.Option(3, help='Rotamer packing seeds to average the binding score over.'),
    grafting: str = typer.Option("indels", help='How to score candidates that cannot be threaded by index: '
                                                 'never, indels (default) or all. Grafting carries far more '
                                                 'fold noise than threading.'),
    campaign_objective: str = typer.Option("binding", help='What the campaign is trying to improve: binding or '
                                                          'stability. Candidates are ranked on this and constrained '
                                                          'on everything else.'),
    max_binding_loss: float = typer.Option(None, help='Discard candidates losing more than this many REU of binding.'),
    max_mutations: int = typer.Option(None, help='Discard candidates carrying more than this many mutations from the parent.'),
    top_n: int = typer.Option(None, help='Keep only the top N candidates after ranking. Requires --complex-structure.'),
    device: str = typer.Option("cuda", help='Torch device used for binding calculations.'),
):
    config = RunConfig(
        heavy_sequence=heavy.strip().upper(),
        light_sequence=light.strip().upper(),
        output_directory=Path(output_dir),
        num_sequences=num_seqs,
        sampling_temperature=sampling_temp,
        seed=seed,
        regions=regions,
        abmpnn_weights=abmpnn_weights,
        proteinmpnn_dir=proteinmpnn_dir,
        design_batch_size=design_batch_size,
        dq_sequence_liabilities=dq_liabilities,
        discard_red_tap=discard_red_tap,
        sap_radius=sap_radius,
        formulation_ph=formulation_ph,
        complex_structure=Path(complex_structure) if complex_structure else None,
        heavy_chain_in_complex=heavy_chain_in_complex,
        light_chain_in_complex=light_chain_in_complex,
        antigen_chains=antigen_chains,
        repack_radius=repack_radius,
        binding_seeds=binding_seeds,
        grafting=grafting,
        campaign_objective=campaign_objective,
        max_binding_loss=max_binding_loss,
        max_mutations=max_mutations,
        top_n=top_n,
        device=device,
    )
    pipeline(config)


if __name__ == "__main__":
    app()
