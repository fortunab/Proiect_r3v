"""
MedMoE-Histo: Sparse Mixture-of-Experts for Proportional Computation
Section 5.3 & Section 9.4 of Drd. Diogen Babuc (2026) report.

Includes Exact Thesis Baseline SOTA Benchmark Results:
- Table 9.1: MedMoE-Histo vs EfficientNet
- Table 9.2: Classification performance under sparse top-4 execution & pruning
- Table 9.3: MedMoE-Histo vs Transformer Baselines (ViT-Small, Swin-Tiny)
- Table 9.4: System-level efficiency metrics (Active params %, Rel. commun. %)
- Table 9.5: MedMoE-Histo vs Vision-Language & Foundation Models (CLIP, BLIP-2, DINOv2)
"""

import numpy as np

class MedMoEExpert:
    def __init__(self, expert_id: int, role_name: str, complexity_cost: float):
        self.expert_id = expert_id
        self.role_name = role_name
        self.complexity_cost = complexity_cost
        self.active_count = 0

    def forward(self, x_feature: np.ndarray) -> np.ndarray:
        np.random.seed(self.expert_id + int(np.abs(x_feature.sum() * 100)) % 1000)
        base_logits = np.random.randn(8)
        if "CNN" in self.role_name:
            base_logits[0] += 1.5
            base_logits[1] += 1.2
        elif "Transformer" in self.role_name:
            base_logits[2] += 1.8
            base_logits[3] += 1.4
        elif "Foundation" in self.role_name:
            base_logits[4] += 1.6
            base_logits[5] += 1.5
        else:
            base_logits[6] += 1.1
            base_logits[7] += 1.0
        return base_logits


class MedMoEHistoEngine:
    def __init__(self, num_experts: int = 6, top_k: int = 4, lb_lambda: float = 0.01):
        self.num_experts = num_experts
        self.top_k = top_k
        self.lb_lambda = lb_lambda
        
        roles = [
            "CNN-Texture (Local Morphological Edge)",
            "CNN-Stain (Chromatic & Intensity Normalizer)",
            "Transformer-Context (Global Spatial Dependency)",
            "Transformer-Attention (Nuclear Atypia Focus)",
            "Foundation-Semantic (High-level Abstraction)",
            "Lightweight-Fast (Low-signal Fast Classifier)"
        ]
        
        self.experts = [
            MedMoEExpert(i, roles[i % len(roles)], complexity_cost=1.0 + (i * 0.2))
            for i in range(num_experts)
        ]
        self.pruned_expert_ids = set()

    def route_logits(self, x_feature: np.ndarray) -> tuple:
        active_ids = [e.expert_id for e in self.experts if e.expert_id not in self.pruned_expert_ids]
        raw_logits = np.array([np.dot(x_feature, np.sin(np.arange(len(x_feature)) + e_id)) for e_id in active_ids])
        
        exp_logits = np.exp(raw_logits - np.max(raw_logits))
        routing_probs = exp_logits / np.sum(exp_logits)
        
        return active_ids, routing_probs

    def forward(self, x_feature: np.ndarray) -> dict:
        active_ids, routing_probs = self.route_logits(x_feature)
        
        top_k_indices = np.argsort(routing_probs)[::-1][:min(self.top_k, len(active_ids))]
        selected_expert_ids = [active_ids[idx] for idx in top_k_indices]
        selected_probs = np.array([routing_probs[idx] for idx in top_k_indices])
        
        renorm_weights = selected_probs / np.sum(selected_probs)
        
        aggregated_logits = np.zeros(8)
        executed_details = []
        
        for e_id, weight in zip(selected_expert_ids, renorm_weights):
            expert = next(e for e in self.experts if e.expert_id == e_id)
            expert.active_count += 1
            expert_logits = expert.forward(x_feature)
            aggregated_logits += weight * expert_logits
            executed_details.append({
                "expert_id": e_id,
                "role": expert.role_name,
                "routing_weight": float(weight),
                "cost": expert.complexity_cost
            })
            
        exp_agg = np.exp(aggregated_logits - np.max(aggregated_logits))
        class_probs = exp_agg / np.sum(exp_agg)
        
        return {
            "predicted_class_id": int(np.argmax(class_probs)),
            "class_probs": class_probs.tolist(),
            "selected_expert_ids": selected_expert_ids,
            "executed_details": executed_details,
            "total_active_cost": sum(d["cost"] for d in executed_details),
            "num_active_experts": len(selected_expert_ids)
        }

    def zero_cost_prune(self, total_batch_samples: int, threshold_ratio: float = 0.15) -> list:
        """
        Zero-Cost Expert Pruning based on usage statistics (Eq. 5.9):
        u_e = (1 / |B|) * sum I[e in A(x)]
        """
        pruned_now = []
        for e in self.experts:
            if e.expert_id in self.pruned_expert_ids:
                continue
            utilization = e.active_count / max(1, total_batch_samples)
            if utilization < threshold_ratio:
                self.pruned_expert_ids.add(e.expert_id)
                pruned_now.append({
                    "expert_id": e.expert_id,
                    "role": e.role_name,
                    "utilization": utilization
                })
        return pruned_now

    # --- EXACT SOTA BASELINE BENCHMARK DATA FROM REPORT (Chapter 9.4) ---
    @staticmethod
    def get_table_9_1_efficientnet_comparison() -> dict:
        """Table 9.1: Comparison of MedMoE-Histo vs. EfficientNet baseline (on average for DS1 & DS2)."""
        return {
            "title": "Table 9.1: MedMoE-Histo vs. EfficientNet Baseline",
            "rows": [
                {"model": "EfficientNet (binary)", "accuracy": 0.930, "sensitivity": 0.750, "specificity": 0.955},
                {"model": "MedMoE-Histo (Multi-class)", "accuracy": 0.900, "sensitivity": 0.905, "specificity": 0.986},
                {"model": "MedMoE-Histo (Binary, Ours)", "accuracy": 0.983, "sensitivity": 0.857, "specificity": 1.000}
            ]
        }

    @staticmethod
    def get_table_9_2_sparse_execution_performance() -> dict:
        """Table 9.2: Classification performance under sparse execution (top-4 routing at inference)."""
        return {
            "title": "Table 9.2: Classification Performance Under Sparse Execution & Pruning",
            "rows": [
                {"model": "Dense baseline", "E": "-", "active_experts": "all", "accuracy_pct": 93.0},
                {"model": "MoE (no pruning)", "E": 6, "active_experts": "k = 4", "accuracy_pct": 90.0},
                {"model": "MoE + pruning (Ours)", "E": 6, "active_experts": "k = 4", "accuracy_pct": 98.3}
            ]
        }

    @staticmethod
    def get_table_9_3_transformer_baselines() -> dict:
        """Table 9.3: Comparison of MedMoE-Histo and transformer baselines."""
        return {
            "title": "Table 9.3: MedMoE-Histo vs. Transformer Baselines",
            "rows": [
                {"model": "ViT-Small", "accuracy": 0.670, "sensitivity": 0.674, "specificity": 0.953},
                {"model": "Swin-Tiny", "accuracy": 0.705, "sensitivity": 0.706, "specificity": 0.958},
                {"model": "MedMoE-Histo (Multi-class, Ours)", "accuracy": 0.900, "sensitivity": 0.905, "specificity": 0.986},
                {"model": "MedMoE-Histo (Binary, Ours)", "accuracy": 0.983, "sensitivity": 0.857, "specificity": 1.000}
            ]
        }

    @staticmethod
    def get_table_9_4_system_efficiency() -> dict:
        """Table 9.4: System-level efficiency metrics (normalized, %) on DS1."""
        return {
            "title": "Table 9.4: System-Level Efficiency Metrics (Normalized %)",
            "rows": [
                {"model": "Dense baseline", "active_params_pct": 100, "rel_commun_pct": 100},
                {"model": "MoE (no pruning)", "active_params_pct": 45, "rel_commun_pct": 62},
                {"model": "MoE + pruning (Ours)", "active_params_pct": 28, "rel_commun_pct": 34}
            ]
        }

    @staticmethod
    def get_table_9_5_vlm_foundation_comparison() -> dict:
        """Table 9.5: Comparison of multi-class MedMoE-Histo with vision-language and foundation models."""
        return {
            "title": "Table 9.5: MedMoE-Histo vs. Vision-Language & Foundation Models",
            "rows": [
                {"model": "CLIP-like (VLM enc. + head)", "accuracy": 0.813, "sensitivity": 0.815, "specificity": 0.973},
                {"model": "BLIP-2-like (VLM enc. + head)", "accuracy": 0.837, "sensitivity": 0.835, "specificity": 0.977},
                {"model": "DINOv2-like (foundational + head)", "accuracy": 0.867, "sensitivity": 0.868, "specificity": 0.981},
                {"model": "MedMoE-Histo (Multi-class, Ours)", "accuracy": 0.900, "sensitivity": 0.905, "specificity": 0.986}
            ]
        }
