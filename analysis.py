#!/usr/bin/env python3
"""
analysis.py

Analyze OSDR brain datasets (e.g., OSD-255 rodent brain RNA-seq from spaceflight)
and model hardware shielding impacts on radiation exposure. The script uses
pandas for data cleaning, matplotlib for visualization, numpy for a shielding
simulation, and optional Biopython FASTA annotation. It also notes potential
future integration with LEIA project tools from Jessica Lee.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import textwrap
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from Bio import SeqIO  # type: ignore[reportMissingImports]
except ImportError:
    SeqIO = None


plt.switch_backend("Agg")


@dataclass(frozen=True)
class ShieldingMaterial:
    name: str
    attenuation_per_cm: float


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    suffix = path.suffix.lower()
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    return pd.read_csv(path, sep=None, engine="python")


def load_counts(path: Path) -> pd.DataFrame:
    df = read_table(path)
    if df.shape[1] < 2:
        raise ValueError("Counts file must include gene IDs and sample columns.")
    df = df.rename(columns={df.columns[0]: "gene_id"})
    df["gene_id"] = df["gene_id"].astype(str)
    df = df.dropna(subset=["gene_id"]).drop_duplicates(subset=["gene_id"])
    df = df.set_index("gene_id")
    counts = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return counts


def load_metadata(path: Path, sample_column: str, condition_column: str) -> pd.DataFrame:
    df = read_table(path)
    missing = [col for col in (sample_column, condition_column) if col not in df.columns]
    if missing:
        raise ValueError(
            f"Metadata file missing columns: {', '.join(missing)}."
        )
    df = df[[sample_column, condition_column]].copy()
    df[sample_column] = df[sample_column].astype(str)
    df[condition_column] = df[condition_column].astype(str)
    return df


def align_counts_with_metadata(
    counts: pd.DataFrame, metadata: pd.DataFrame, sample_column: str
) -> pd.DataFrame:
    sample_ids = metadata[sample_column].tolist()
    available = [sample for sample in sample_ids if sample in counts.columns]
    missing = sorted(set(sample_ids) - set(available))
    if not available:
        raise ValueError("No overlap between counts columns and metadata samples.")
    if missing:
        print(
            f"Warning: samples missing from counts matrix: {', '.join(missing)}",
            file=sys.stderr,
        )
    return counts[available]


def normalize_counts(counts: pd.DataFrame) -> pd.DataFrame:
    counts = counts.astype(float)
    library_sizes = counts.sum(axis=0).replace(0, np.nan)
    cpm = counts.div(library_sizes, axis=1) * 1e6
    cpm = cpm.fillna(0.0)
    return np.log2(cpm + 1)


def compute_log2fc(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    sample_column: str,
    condition_column: str,
    microgravity_label: str,
    ground_label: str,
) -> pd.DataFrame:
    condition_map = metadata.set_index(sample_column)[condition_column].to_dict()
    microgravity_samples = [
        sample for sample in expression.columns
        if condition_map.get(sample) == microgravity_label
    ]
    ground_samples = [
        sample for sample in expression.columns
        if condition_map.get(sample) == ground_label
    ]
    if not microgravity_samples or not ground_samples:
        raise ValueError(
            "Missing required condition samples for microgravity or ground."
        )
    microgravity_mean = expression[microgravity_samples].mean(axis=1)
    ground_mean = expression[ground_samples].mean(axis=1)
    log2fc = microgravity_mean - ground_mean
    result = pd.DataFrame(
        {
            "microgravity_mean": microgravity_mean,
            "ground_mean": ground_mean,
            "log2fc": log2fc,
        }
    )
    result.index.name = "gene_id"
    return result.sort_values("log2fc", ascending=False)


def plot_gene_changes(
    changes: pd.DataFrame, outdir: Path, top_n: int = 15
) -> Path:
    top_up = changes.nlargest(top_n, "log2fc")
    top_down = changes.nsmallest(top_n, "log2fc")
    combined = pd.concat([top_up, top_down]).sort_values("log2fc")
    colors = ["#d62728" if value < 0 else "#1f77b4" for value in combined["log2fc"]]

    plt.figure(figsize=(10, 8))
    plt.barh(combined.index, combined["log2fc"], color=colors)
    plt.axvline(0, color="#333333", linewidth=1)
    plt.xlabel("Log2 fold change (microgravity - ground)")
    plt.title("Top microgravity gene expression changes")
    plt.tight_layout()

    output_path = outdir / "microgravity_gene_changes.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def default_shielding_materials() -> List[ShieldingMaterial]:
    return [
        ShieldingMaterial("Aluminum", 0.05),
        ShieldingMaterial("Polyethylene", 0.12),
        ShieldingMaterial("Water", 0.08),
        ShieldingMaterial("Tungsten", 0.18),
    ]


def simulate_dose_reduction(
    materials: Iterable[ShieldingMaterial],
    thicknesses_cm: np.ndarray,
    base_dose_gy: float,
) -> pd.DataFrame:
    rows = []
    for material in materials:
        for thickness in thicknesses_cm:
            dose = base_dose_gy * np.exp(-material.attenuation_per_cm * thickness)
            reduction = 1 - (dose / base_dose_gy)
            rows.append(
                {
                    "material": material.name,
                    "thickness_cm": float(thickness),
                    "dose_gy": float(dose),
                    "dose_reduction": float(reduction),
                }
            )
    return pd.DataFrame(rows)


def plot_shielding_simulation(simulation: pd.DataFrame, outdir: Path) -> Path:
    plt.figure(figsize=(9, 6))
    for material, group in simulation.groupby("material"):
        plt.plot(group["thickness_cm"], group["dose_gy"], label=material)
    plt.xlabel("Shielding thickness (cm)")
    plt.ylabel("Predicted dose (Gy)")
    plt.title("Radiation dose reduction by shielding material")
    plt.legend()
    plt.tight_layout()

    output_path = outdir / "shielding_dose_reduction.png"
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def select_material(
    materials: List[ShieldingMaterial], name: str | None
) -> ShieldingMaterial:
    if not name:
        return materials[0]
    normalized = {material.name.lower(): material for material in materials}
    if name.lower() in normalized:
        return normalized[name.lower()]
    for material in materials:
        if material.name.lower().startswith(name.lower()):
            return material
    available = ", ".join(material.name for material in materials)
    raise ValueError(f"Unknown material '{name}'. Available: {available}")


def compute_dose(
    material: ShieldingMaterial, thickness_cm: float, base_dose_gy: float
) -> float:
    return float(base_dose_gy * np.exp(-material.attenuation_per_cm * thickness_cm))


def apply_radiation_impact_to_expression(
    changes: pd.DataFrame,
    dose_gy: float,
    base_dose_gy: float,
    sensitivity: float,
) -> pd.DataFrame:
    if base_dose_gy <= 0:
        raise ValueError("Base dose must be greater than zero.")
    dose_ratio = dose_gy / base_dose_gy
    adjusted = changes.copy()
    adjusted["radiation_dose_gy"] = dose_gy
    adjusted["dose_ratio"] = dose_ratio
    adjusted["radiation_stress_score"] = sensitivity * dose_ratio
    adjusted["radiation_adjusted_log2fc"] = (
        adjusted["log2fc"] + adjusted["radiation_stress_score"]
    )
    adjusted["brain_resilience_index"] = 1.0 / (1.0 + dose_ratio)
    return adjusted


def annotate_with_fasta(fasta_path: Path) -> pd.DataFrame:
    if SeqIO is None:
        raise RuntimeError(
            "Biopython is required for FASTA annotation. "
            "Install with: pip install biopython"
        )
    rows = []
    for record in SeqIO.parse(str(fasta_path), "fasta"):
        sequence = str(record.seq).upper()
        length = len(sequence)
        gc_content = 0.0
        if length:
            gc_content = (sequence.count("G") + sequence.count("C")) / length
        rows.append(
            {
                "gene_id": record.id,
                "sequence_length": length,
                "gc_content": gc_content,
            }
        )
    return pd.DataFrame(rows).set_index("gene_id")


def create_demo_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    genes = [f"Gene_{index:04d}" for index in range(1, 501)]
    samples = ["MG_1", "MG_2", "MG_3", "GR_1", "GR_2", "GR_3"]
    counts = rng.poisson(lam=120, size=(len(genes), len(samples)))
    effect_genes = rng.choice(len(genes), size=30, replace=False)
    counts[effect_genes, :3] = counts[effect_genes, :3] * rng.uniform(
        1.2, 2.0, size=(len(effect_genes), 1)
    )
    counts_df = pd.DataFrame(counts, index=genes, columns=samples)
    metadata_df = pd.DataFrame(
        {
            "sample_id": samples,
            "condition": ["microgravity"] * 3 + ["ground"] * 3,
        }
    )
    return counts_df, metadata_df


def parse_args() -> argparse.Namespace:
    description = (
        "Analyze OSDR brain datasets and simulate radiation shielding impacts."
    )
    epilog = textwrap.dedent(
        """\
        Example:
          python analysis.py --counts counts.csv --metadata metadata.csv \\
            --simulate-shielding --shielding-material Polyethylene

        Note: This script can integrate with LEIA project tools from Jessica Lee
        as a future extension point.
        """
    )
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument("--counts", type=Path, help="Path to counts matrix.")
    parser.add_argument("--metadata", type=Path, help="Path to sample metadata.")
    parser.add_argument(
        "--sample-column",
        default="sample_id",
        help="Metadata column for sample IDs.",
    )
    parser.add_argument(
        "--condition-column",
        default="condition",
        help="Metadata column for condition labels.",
    )
    parser.add_argument(
        "--microgravity-label",
        default="microgravity",
        help="Condition label for microgravity samples.",
    )
    parser.add_argument(
        "--ground-label",
        default="ground",
        help="Condition label for ground controls.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for plots and tables.",
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        help="Optional FASTA file for Biopython annotation.",
    )
    parser.add_argument(
        "--simulate-shielding",
        action="store_true",
        help="Run shielding simulation across materials.",
    )
    parser.add_argument(
        "--shielding-material",
        default="Polyethylene",
        help="Material for radiation impact calculation.",
    )
    parser.add_argument(
        "--shielding-thickness-cm",
        type=float,
        default=5.0,
        help="Shielding thickness in centimeters.",
    )
    parser.add_argument(
        "--base-dose-gy",
        type=float,
        default=0.5,
        help="Baseline radiation dose in Gray.",
    )
    parser.add_argument(
        "--dose-sensitivity",
        type=float,
        default=0.15,
        help="Scaling factor linking dose to gene expression impact.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a demo with synthetic data.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        counts, metadata = create_demo_data()
    else:
        if not args.counts or not args.metadata:
            raise SystemExit(
                "Provide --counts and --metadata or run with --demo."
            )
        counts = load_counts(args.counts)
        metadata = load_metadata(
            args.metadata, args.sample_column, args.condition_column
        )

    counts = align_counts_with_metadata(counts, metadata, args.sample_column)
    expression = normalize_counts(counts)
    changes = compute_log2fc(
        expression,
        metadata,
        args.sample_column,
        args.condition_column,
        args.microgravity_label,
        args.ground_label,
    )

    if args.fasta:
        annotation = annotate_with_fasta(args.fasta)
        changes = changes.join(annotation, how="left")

    changes_path = args.outdir / "gene_expression_changes.csv"
    changes.to_csv(changes_path)
    plot_gene_changes(changes, args.outdir)

    materials = default_shielding_materials()
    if args.simulate_shielding:
        max_thickness = max(20.0, args.shielding_thickness_cm * 2)
        thicknesses = np.linspace(0, max_thickness, 41)
        simulation = simulate_dose_reduction(
            materials, thicknesses, args.base_dose_gy
        )
        simulation_path = args.outdir / "shielding_simulation.csv"
        simulation.to_csv(simulation_path, index=False)
        plot_shielding_simulation(simulation, args.outdir)

    selected_material = select_material(materials, args.shielding_material)
    dose_gy = compute_dose(
        selected_material, args.shielding_thickness_cm, args.base_dose_gy
    )
    adjusted = apply_radiation_impact_to_expression(
        changes, dose_gy, args.base_dose_gy, args.dose_sensitivity
    )
    adjusted_path = args.outdir / "radiation_adjusted_gene_changes.csv"
    adjusted.to_csv(adjusted_path)

    print(f"Wrote gene expression changes: {changes_path}")
    print(f"Wrote radiation-adjusted changes: {adjusted_path}")
    if args.simulate_shielding:
        print("Shielding simulation completed.")
    print(
        "Note: LEIA project tooling integration by Jessica Lee can be added "
        "as a downstream analysis step."
    )


if __name__ == "__main__":
    main()
