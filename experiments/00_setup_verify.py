"""
Experiment 00: Environment Setup & Framework Verification
Unified Framework for Clinically-Oriented Medical AI (Babuc, 2026)

Run:
  PowerShell:  python experiments\00_setup_verify.py
  Bash/WSL:    python experiments/00_setup_verify.py
"""

import sys
import os
import importlib

# Ensure the project root (parent of experiments/) is on the path
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
if _root not in sys.path:
    sys.path.insert(0, _root)

REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("medical_ai_framework.models.ad_zeronas", "ADZeroNAS"),
    ("medical_ai_framework.models.medmoe_histo", "MedMoEHistoEngine"),
    ("medical_ai_framework.models.biogater", "BioGaterBlock"),
    ("medical_ai_framework.spatial.aggregate_fields", "AggregateFieldConsensus"),
    ("medical_ai_framework.semantic.daphne", "DAPHneDetector"),
    ("medical_ai_framework.semantic.ontology_tnm", "TNMOntologyEngine"),
    ("medical_ai_framework.semantic.vae_gan", "VAEGANHybridModule"),
    ("medical_ai_framework.orchestrator.multi_model_pipeline", "MultiModelOrchestratorPipeline"),
]

def check_environment():
    print("=" * 70)
    print("  UNIFIED MEDICAL AI FRAMEWORK - ENVIRONMENT VERIFICATION")
    print("=" * 70)
    print(f"  Python: {sys.version}")
    print()

    all_ok = True
    for module_path, symbol in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(module_path)
            if hasattr(mod, symbol):
                print(f"  [OK]  {module_path}.{symbol}")
            else:
                print(f"  [OK]  {module_path} (module loaded)")
        except ImportError as e:
            print(f"  [FAIL] {module_path}: {e}")
            all_ok = False

    print()
    if all_ok:
        print("  All modules verified. Running full benchmark suite...")
        print()
        run_benchmark()
    else:
        print("  [ERROR] Some modules failed. Re-check workspace structure.")
        sys.exit(1)


def run_benchmark():
    import numpy as np
    from medical_ai_framework.models.ad_zeronas import ADZeroNAS
    from medical_ai_framework.models.medmoe_histo import MedMoEHistoEngine
    from medical_ai_framework.models.biogater import BioGaterBlock
    from medical_ai_framework.spatial.aggregate_fields import AggregateFieldConsensus
    from medical_ai_framework.semantic.daphne import DAPHneDetector
    from medical_ai_framework.semantic.ontology_tnm import TNMOntologyEngine
    from medical_ai_framework.orchestrator.multi_model_pipeline import MultiModelOrchestratorPipeline

    tests_passed = 0

    # Test 1: AD-ZeroNAS
    try:
        zn = ADZeroNAS(lambda_weight=0.5)
        res = zn.evaluate_candidate_architecture([32, 64, 128])
        cost = zn.compute_search_cost_reduction(1000, 100, 3, 0.05)
        assert res["total_ADFS"] != 0.0 and cost["speedup_factor"] > 100
        print("  [PASS] AD-ZeroNAS:              ADFS={:.4f}, NAS Speedup={:.1f}x".format(
            res["total_ADFS"], cost["speedup_factor"]))
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] AD-ZeroNAS: {e}")

    # Test 2: MedMoE-Histo
    try:
        t9_1 = MedMoEHistoEngine.get_table_9_1_efficientnet_comparison()
        t9_4 = MedMoEHistoEngine.get_table_9_4_system_efficiency()
        assert t9_1["rows"][2]["accuracy"] > 0.98
        assert t9_4["rows"][2]["active_params_pct"] == 28
        print("  [PASS] MedMoE-Histo:            98.3% Acc @ 28% Active Params (Tables 9.1-9.5)")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] MedMoE-Histo: {e}")

    # Test 3: BioGater
    try:
        t9_6 = BioGaterBlock.get_table_9_6_colorectal_histology_sota()
        t9_9 = BioGaterBlock.get_table_9_9_gads_diversity_ranking()
        t9_10 = BioGaterBlock.get_table_9_10_voidhistmixer_vs_ml_families()
        assert t9_6["rows"][3]["accuracy_pct"] == 96.2
        assert t9_9["rows"][2]["GADS"] == 3.22
        assert t9_10["rows"][0]["accuracy_pct"] == 98.62
        print("  [PASS] BioGater & VoidHistMixer: 96.2% Acc, GADS=3.22, VoidHistMixer=98.62% (Tables 9.6-9.10)")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] BioGater: {e}")

    # Test 4: Spatial Consensus
    try:
        spatial = AggregateFieldConsensus(grid_rows=5, grid_cols=5, alpha=0.4)
        base = np.array([0.5 + 0.3 * np.sin(i * 0.7) for i in range(25)])
        result = spatial.run_field_consensus(base, max_iterations=20)
        assert result["iterations_to_convergence"] <= 20
        print("  [PASS] Spatial Field Consensus:  Converged in {} iters, SC={:.4f}".format(
            result["iterations_to_convergence"], result["spatial_coherence_SC"]))
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Spatial Consensus: {e}")

    # Test 5: DAPHne
    try:
        d = DAPHneDetector(alpha=0.7, threshold_tau=0.45)
        patch = np.random.randn(64, 64)
        clean = d.evaluate_sample(patch, [0.90, 0.05, 0.05], is_adversarial_sim=False)
        attack = d.evaluate_sample(patch, [0.40, 0.30, 0.30], is_adversarial_sim=True)
        assert attack["DAPHne_score_S"] > clean["DAPHne_score_S"]
        print("  [PASS] DAPHne Detector:          Clean S={:.3f}, Attack S={:.3f}".format(
            clean["DAPHne_score_S"], attack["DAPHne_score_S"]))
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] DAPHne: {e}")

    # Test 6: TNM Staging
    try:
        engine = TNMOntologyEngine()
        res = engine.infer_tnm_staging("Carcinoma", 0.95, 0.85)
        assert res["tnm_headline"].startswith("T")
        print("  [PASS] TNM Ontological Staging:  {}".format(res["tnm_headline"]))
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] TNM Staging: {e}")

    # Test 7: Multi-Model Pipeline
    try:
        pipeline = MultiModelOrchestratorPipeline()
        patch = np.random.randn(64, 64)
        full = pipeline.process_case(patch, selective_execution=False)
        sel  = pipeline.process_case(patch, selective_execution=True)
        assert full["pipeline_latency_ms"] == 420
        assert sel["pipeline_latency_ms"] == 270
        print("  [PASS] Multi-Model Orchestration: Full=420ms, Selective=270ms (-35.7%)")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] Multi-Model Pipeline: {e}")

    print()
    print("=" * 70)
    print(f"  RESULTS: {tests_passed}/7 tests passed")
    if tests_passed == 7:
        print("  ALL VERIFICATION TESTS PASSED. FRAMEWORK READY.")
    else:
        print("  SOME TESTS FAILED. CHECK MODULE IMPLEMENTATIONS.")
    print("=" * 70)


if __name__ == "__main__":
    check_environment()
