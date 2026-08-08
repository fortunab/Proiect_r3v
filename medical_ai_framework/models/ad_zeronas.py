"""
AD-ZeroNAS: Efficient Neural Architecture Selection through Zero-Cost Estimation
Section 5.2 of Drd. Diogen Babuc (2026) report.

Key Equations & Formulas:
1. Activation Diversity Function Score (ADFS) - Eq. (5.1, 5.2, 5.3):
    AV = (1/N) * sum_{i=1}^N var(A_i)
    CS = (1/N^2) * sum_{i=1}^N sum_{j=1}^N (A_i . A_j) / (||A_i|| * ||A_j||)
    ADFS = AV - lambda * CS

2. Zero-Shot NAS Search Cost Reduction - Eq. (5.5, 5.6):
    T_NAS = N * E * C
    T_Zero-shot = k * N * E' * C,  where k << 1, E' << E

3. AdamW Weight Decay Correction - Eq. (5.4):
    theta_t = theta_{t-1} - alpha * (m_t / (sqrt(v_t) + epsilon) + lambda * theta_{t-1})
"""

import numpy as np

class ADZeroNAS:
    def __init__(self, lambda_weight: float = 0.5):
        self.lambda_weight = lambda_weight

    def compute_activation_variance(self, activation_maps: np.ndarray) -> float:
        """
        Computes Activation Variance (AV) across filters (Eq. 5.1).
        activation_maps shape: (N_filters, Height, Width)
        """
        N = activation_maps.shape[0]
        if N == 0:
            return 0.0
        variances = [np.var(activation_maps[i]) for i in range(N)]
        return float(np.mean(variances))

    def compute_cosine_similarity_penalty(self, activation_maps: np.ndarray) -> float:
        """
        Computes Cosine Similarity (CS) penalty across filter pairs (Eq. 5.2).
        """
        N = activation_maps.shape[0]
        if N <= 1:
            return 0.0
        
        flat_maps = activation_maps.reshape(N, -1)
        norms = np.linalg.norm(flat_maps, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        
        normalized_maps = flat_maps / norms
        sim_matrix = np.dot(normalized_maps, normalized_maps.T)
        
        return float(np.sum(sim_matrix) / (N * N))

    def compute_adfs(self, activation_maps: np.ndarray) -> dict:
        """
        Computes full ADFS score (Eq. 5.3): ADFS = AV - lambda * CS
        """
        av = self.compute_activation_variance(activation_maps)
        cs = self.compute_cosine_similarity_penalty(activation_maps)
        adfs = av - (self.lambda_weight * cs)
        
        return {
            "AV": av,
            "CS": cs,
            "ADFS": adfs,
            "lambda": self.lambda_weight
        }

    def compute_search_cost_reduction(self, N_architectures: int = 1000, E_full_epochs: int = 100, E_constrained_epochs: int = 3, k_fraction: float = 0.05, cost_per_epoch: float = 1.0) -> dict:
        """
        Calculates compute cost reduction ratio comparing traditional NAS vs AD-ZeroNAS (Eq. 5.5, 5.6).
        T_NAS = N * E * C
        T_ZeroShot = k * N * E' * C
        """
        T_traditional_NAS = N_architectures * E_full_epochs * cost_per_epoch
        T_zeroshot_NAS = k_fraction * N_architectures * E_constrained_epochs * cost_per_epoch
        reduction_percentage = (1.0 - (T_zeroshot_NAS / T_traditional_NAS)) * 100.0
        
        return {
            "T_traditional_NAS_GPU_hours": T_traditional_NAS,
            "T_zeroshot_NAS_GPU_hours": T_zeroshot_NAS,
            "speedup_factor": T_traditional_NAS / max(1e-8, T_zeroshot_NAS),
            "cost_reduction_pct": reduction_percentage,
            "evaluated_architectures": N_architectures,
            "selected_subset_count": int(k_fraction * N_architectures)
        }

    def evaluate_candidate_architecture(self, layer_channels: list, input_shape=(3, 64, 64)) -> dict:
        """
        Evaluates candidate architecture using ADFS proxy.
        """
        np.random.seed(42)
        simulated_activations = []
        for ch in layer_channels:
            raw_act = np.random.randn(ch, input_shape[1], input_shape[2])
            act = np.maximum(0, raw_act)
            simulated_activations.append(act)
        
        layer_scores = [self.compute_adfs(act) for act in simulated_activations]
        total_adfs = sum(score["ADFS"] for score in layer_scores)
        
        return {
            "channels_config": layer_channels,
            "layer_scores": layer_scores,
            "total_ADFS": total_adfs,
            "param_estimate": sum(ch * 3 * 3 * (layer_channels[max(0, i-1)] if i > 0 else input_shape[0]) for i, ch in enumerate(layer_channels))
        }

    def export_fedml_deployment_config(self, selected_architecture: list) -> dict:
        """
        Simulates FedML MLOps platform pipeline configuration export (Figure 5.1).
        """
        return {
            "pipeline": "FedML_AD_ZeroNAS_MLOps",
            "scoring_proxy": "ADFS",
            "selected_channels": selected_architecture,
            "federated_dropout_sampling": True,
            "optimizer": "AdamW (lr=1e-4, weight_decay=1e-4)",
            "target_nodes": ["hospital_alpha_lab", "hospital_beta_lab", "edge_clinic_gamma"]
        }
