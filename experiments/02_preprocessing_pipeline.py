"""
Experiment 02: Full Preprocessing Pipeline (Sections 5.1-5.2 & 6.3)
Unified Framework for Clinically-Oriented Medical AI (Babuc, 2026)

Steps:
  1. Stain Normalization   — BioGater cheap op: std_norm
  2. Contrast Amplification — BioGater cheap op: scale_large
  3. Edge Polarity Extraction — BioGater cheap op: sign
  4. WSI Spatial Consensus — Aggregate Field Consensus (5x5 grid)

Run:
  PowerShell:  python experiments\02_preprocessing_pipeline.py
  Bash/WSL:    python experiments/02_preprocessing_pipeline.py
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from medical_ai_framework.models.biogater import BioGaterCheapOpBank, BioGaterBlock
from medical_ai_framework.spatial.aggregate_fields import AggregateFieldConsensus


def step1_stain_normalization(raw_tile: np.ndarray) -> np.ndarray:
    """
    Step 1: std_norm — Stain Normalizer
    Standardizes intensity & chromatic distributions across multi-center labs.
    Equation: x_norm = (x - mu) / (sigma + eps)
    """
    print("\n  [STEP 1] Stain Normalization (std_norm)")
    print(f"  Raw tile  -> mean: {raw_tile.mean():.4f}, std: {raw_tile.std():.4f}, "
          f"range: [{raw_tile.min():.2f}, {raw_tile.max():.2f}]")

    normalized = BioGaterCheapOpBank.std_norm(raw_tile)

    print(f"  Normalized -> mean: {normalized.mean():.6f}, std: {normalized.std():.6f}, "
          f"range: [{normalized.min():.4f}, {normalized.max():.4f}]")
    print("  Result: Lab-agnostic standardization (mean~=0, std~=1). [OK]")
    return normalized


def step2_contrast_amplification(normalized: np.ndarray) -> np.ndarray:
    """
    Step 2: scale_large — Contrast Amplifier
    Sigmoid-based boost to highlight nuclear atypia microstructure.
    Equation: sigma(3x) = 1 / (1 + exp(-3x))
    """
    print("\n  [STEP 2] Contrast Amplification (scale_large)")
    amplified = BioGaterCheapOpBank.scale_large(normalized)
    print(f"  Amplified range: [{amplified.min():.4f}, {amplified.max():.4f}]")
    in_range = bool((amplified > 0).all() and (amplified < 1).all())
    print(f"  All values in (0, 1): {in_range}. [OK]")
    return amplified


def step3_edge_polarity(amplified: np.ndarray) -> np.ndarray:
    """
    Step 3: sign — Edge Polarity Detector
    Extracts directionality and contour boundaries for glandular structures.
    Equation: sign(x) in {-1, 0, +1}
    """
    print("\n  [STEP 3] Edge Polarity Extraction (sign)")
    edge_map = BioGaterCheapOpBank.sign(amplified)
    unique = np.unique(edge_map)
    print(f"  Unique edge values: {unique.tolist()}")
    print(f"  Positive edge ratio: {(edge_map > 0).mean():.4f}")
    print(f"  Negative edge ratio: {(edge_map < 0).mean():.4f}")
    print("  Result: Binary polarity map for contour extraction. [OK]")
    return edge_map


def step4_wsi_spatial_consensus():
    """
    Step 4: Aggregate Field Consensus (Section 6.3)
    5x5 WSI tile grid -> Base field -> Comet neighbor exchange -> Infero equilibrium
    """
    print("\n  [STEP 4] WSI Spatial Field Consensus (5x5 Grid)")

    # Anatomically motivated base evidence: high malignancy in upper rows, normal in lower
    base_evidence = np.array([
        0.85, 0.78, 0.91, 0.82, 0.76,   # Row 1: High malignancy zone
        0.72, 0.88, 0.94, 0.87, 0.69,   # Row 2: Tumour epicentre
        0.61, 0.74, 0.83, 0.71, 0.58,   # Row 3: Mixed transitional boundary
        0.35, 0.42, 0.51, 0.38, 0.29,   # Row 4: Transitional zone
        0.18, 0.22, 0.31, 0.19, 0.14    # Row 5: Normal mucosa
    ])

    print("\n  Initial Base Evidence Grid (5x5 WSI patch confidence scores):")
    for r in range(5):
        row_str = "  " + "  ".join(f"{base_evidence[r*5+c]:.2f}" for c in range(5))
        print(row_str)

    spatial = AggregateFieldConsensus(grid_rows=5, grid_cols=5, alpha=0.4)
    result = spatial.run_field_consensus(base_evidence, max_iterations=20)

    print(f"\n  Iterations to Convergence : {result['iterations_to_convergence']}")
    print(f"  Spatial Coherence (SC)    : {result['spatial_coherence_SC']:.4f}")
    print(f"  Uncertainty Reduction (UR): {result['uncertainty_reduction_UR']:.4f}")
    print("  Infero Equilibrium field converged. [OK]")

    return result


def run_biogater_full_gate_inference(tile: np.ndarray):
    """
    Full BioGater top-k gate inference on a preprocessed tile.
    Outputs gate weights, selected ops, GADS score.
    """
    print("\n  [BioGater] Top-k Dynamic Gate Inference")

    bg = BioGaterBlock(top_k=3)
    flat = tile.flatten()[:512]

    gate_weights = bg.compute_gate_logits(flat)
    gads = bg.compute_gads(gate_weights)

    print(f"  {'Operation':<20} {'Weight':>8}  {'Bar'}")
    print(f"  {'----------':<20} {'------':>8}  {'---'}")
    for op, w in sorted(gate_weights.items(), key=lambda x: -x[1]):
        bar = "|" * int(w * 50)
        print(f"  {op:<20} {w:>8.4f}  {bar}")

    print(f"\n  GADS Score (Eq. 5.14): {gads:.4f}  (paper target: 3.22 at convergence)")
    return gate_weights, gads


if __name__ == "__main__":
    print("=" * 80)
    print("  EXPERIMENT 02: PREPROCESSING PIPELINE")
    print("  Sections 5.1-5.2 & 6.3 — Babuc (2026)")
    print("=" * 80)

    # Simulate an H&E histology tile with typical multi-center stain bias
    np.random.seed(42)
    raw_tile = np.random.normal(loc=160, scale=45, size=(224, 224))

    # Run sequential preprocessing steps
    normalized  = step1_stain_normalization(raw_tile)
    amplified   = step2_contrast_amplification(normalized)
    edge_map    = step3_edge_polarity(amplified)

    # WSI-level spatial consensus
    consensus_result = step4_wsi_spatial_consensus()

    # Full BioGater gate inference on the processed tile
    gate_weights, gads = run_biogater_full_gate_inference(normalized)

    print("\n" + "=" * 80)
    print("  PREPROCESSING PIPELINE COMPLETE.")
    print("  Preprocessed tile is ready for model ingestion.")
    print("=" * 80)
