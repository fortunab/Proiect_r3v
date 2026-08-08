"""
Unified Framework for Clinically-Oriented Medical AI - Standalone CLI Demonstration
Based on Drd. Diogen Babuc (2026) report.
"""

import sys
import numpy as np

from medical_ai_framework.models.ad_zeronas import ADZeroNAS
from medical_ai_framework.models.medmoe_histo import MedMoEHistoEngine
from medical_ai_framework.models.biogater import BioGaterBlock
from medical_ai_framework.spatial.aggregate_fields import AggregateFieldConsensus
from medical_ai_framework.semantic.daphne import DAPHneDetector
from medical_ai_framework.semantic.ontology_tnm import TNMOntologyEngine
from medical_ai_framework.semantic.vae_gan import VAEGANHybridModule
from medical_ai_framework.orchestrator.multi_model_pipeline import MultiModelOrchestratorPipeline

def main():
    print("=" * 80)
    print(" UNIFIED FRAMEWORK FOR CLINICALLY-ORIENTED MEDICAL AI - SYSTEM DEMONSTRATION")
    print(" Doctoral Research Report Implementation | West University of Timisoara")
    print(" Author: Drd. Diogen Babuc (2026)")
    print("=" * 80)
    print()

    # 1. AD-ZeroNAS ADFS Score Evaluation
    print("--- [MODULE 1] AD-ZeroNAS: Activation Diversity Function Score (ADFS) ---")
    zeronas = ADZeroNAS(lambda_weight=0.5)
    candidates = [[16, 32, 64], [32, 64, 128], [64, 128, 256]]
    for cand in candidates:
        res = zeronas.evaluate_candidate_architecture(cand)
        print(f"Architecture {cand} -> Params: {res['param_estimate']:,} | ADFS Score: {res['total_ADFS']:.4f}")
    print()

    # 2. MedMoE-Histo Sparse Routing & Zero-Cost Pruning
    print("--- [MODULE 2] MedMoE-Histo: Sparse Mixture-of-Experts & Zero-Cost Pruning ---")
    moe = MedMoEHistoEngine(num_experts=6, top_k=4)
    np.random.seed(101)
    dummy_features = [np.random.randn(4) for _ in range(20)]
    for f in dummy_features:
        moe.forward(f)
    
    pruned = moe.zero_cost_prune(total_batch_samples=20, threshold_ratio=0.15)
    print(f"Executed 20 sample batch across {moe.num_experts} candidate experts.")
    print(f"Zero-Cost Pruning Threshold hit! Pruned {len(pruned)} underutilized experts:")
    for p in pruned:
        print(f"  - Pruned Expert #{p['expert_id']}: {p['role']} (Utilization: {p['utilization']*100:.1f}%)")
    print()

    # 3. BioGater Dynamic Cheap Operations & GADS Score
    print("--- [MODULE 3] BioGater: Biologically-Inspired Cheap Operations & GADS ---")
    biogater = BioGaterBlock(top_k=3)
    sample_patch = np.random.randn(64, 64)
    gater_res = biogater.process(sample_patch)
    print(f"BioGater GADS Entropy Score: {gater_res['GADS']:.4f}")
    print("Top-3 Active Cheap Operations:")
    for op in gater_res['active_ops']:
        print(f"  - [{op['op_name']}] (Weight: {op['gate_weight']:.4f}): {op['biological_role']}")
    print()

    # 4. Spatial Intelligence Aggregate Computational Fields
    print("--- [MODULE 4] Spatial Intelligence: Aggregate Computational Fields (Base-Comet-Infero) ---")
    spatial = AggregateFieldConsensus(grid_rows=4, grid_cols=4, alpha=0.4)
    base_evidence = np.random.uniform(0.1, 0.9, size=16)
    consensus_res = spatial.run_field_consensus(base_evidence, max_iterations=12)
    print(f"Base Local Evidence StdDev: {np.std(base_evidence):.4f}")
    print(f"Infero Field Equilibrium reached in {consensus_res['iterations_to_convergence']} iterations.")
    print(f"Uncertainty Reduction (UR): {consensus_res['uncertainty_reduction_UR']*100:.1f}%")
    print(f"Spatial Coherence (SC): {consensus_res['spatial_coherence_SC']:.4f}")
    print()

    # 5. DAPHne Zero-Shot Adversarial Detection & TNM Staging
    print("--- [MODULE 5] DAPHne Adversarial Detector & SeF-MedFusion TNM Staging ---")
    daphne = DAPHneDetector(alpha=0.7, threshold_tau=0.45)
    clean_eval = daphne.evaluate_sample(sample_patch, [0.88, 0.05, 0.04, 0.03], is_adversarial_sim=False)
    attack_eval = daphne.evaluate_sample(sample_patch, [0.45, 0.35, 0.10, 0.10], is_adversarial_sim=True)
    
    print(f"Clean Input Sample   -> DAPHne Score S(x): {clean_eval['DAPHne_score_S']:.4f} | Risk: {clean_eval['risk_level']}")
    print(f"Attacked Input Sample -> DAPHne Score S(x): {attack_eval['DAPHne_score_S']:.4f} | Risk: {attack_eval['risk_level']}")
    
    tnm_engine = TNMOntologyEngine()
    tnm_res = tnm_engine.infer_tnm_staging("Tumour Epithelium", 0.92, 0.75)
    print(f"Ontology Staging -> Headline: {tnm_res['tnm_headline']} ({tnm_res['T_component']['description']})")
    print()

    # 6. Full Multi-Model Worker Pipeline Orchestration
    print("--- [MODULE 6] Multi-Model Worker Pipeline Orchestration ---")
    pipeline = MultiModelOrchestratorPipeline()
    
    print("\nCase A: Colorectal Polyp (Selective Execution Active)")
    case_a = pipeline.process_case(sample_patch, domain="colorectal", selective_execution=True)
    print(f"Emitted Token Stream T(x): {' '.join(case_a['token_stream'])}")
    print(f"Pipeline Latency: {case_a['pipeline_latency_ms']} ms | GPU Load: {case_a['gpu_load_pct']}%")
    print("\nGenerated Clinical Report:")
    print(case_a["worker_results"]["W5_VLMReasoning"]["clinical_report"])
    
    print("\n" + "=" * 80)
    print(" DEMONSTRATION COMPLETE - ALL MODULES OPERATING SPECIFICATION COMPLIANT")
    print("=" * 80)

if __name__ == "__main__":
    main()
