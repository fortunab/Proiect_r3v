"""
BioGater: Dynamic and Interpretable Gating for Selective Computation
Section 5.4, Section 9.5 & Section 9.6 of Drd. Diogen Babuc (2026) report.

Biologically-aligned cheap operations bank:
- std_norm: Stain Normalizer (standardizes intensity and color distributions)
- scale_large: Contrast Amplifier (highlights micro-textural nuclear atypia)
- sign: Edge Detector (extracts polarity and edge boundaries)
- binarize: Discretizer (thresholds continuous responses into discrete morphological maps)
- reverse: Texture Shift (polarity inversion)

Includes exact SOTA baseline tables from report:
- Table 9.6: Colorectal Histology dataset performance
- Table 9.7: PolypGen dataset performance
- Table 9.8: Cervical Cytology dataset performance
- Table 9.9: GADS score comparison across models
- Figure 9.7: BioGater Ablation study
- Table 9.10: VoidHistMixer vs CNN/ViT/MLP-Mixer baselines
"""

import numpy as np

class BioGaterCheapOpBank:
    @staticmethod
    def std_norm(x: np.ndarray) -> np.ndarray:
        mean = np.mean(x)
        std = np.std(x) + 1e-6
        return (x - mean) / std

    @staticmethod
    def scale_large(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-3.0 * x))

    @staticmethod
    def sign(x: np.ndarray) -> np.ndarray:
        return np.sign(x)

    @staticmethod
    def binarize(x: np.ndarray) -> np.ndarray:
        med = np.median(x)
        return (x > med).astype(float)

    @staticmethod
    def reverse(x: np.ndarray) -> np.ndarray:
        return -1.0 * x


class BioGaterBlock:
    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self.ops = {
            "std_norm": BioGaterCheapOpBank.std_norm,
            "scale_large": BioGaterCheapOpBank.scale_large,
            "sign": BioGaterCheapOpBank.sign,
            "binarize": BioGaterCheapOpBank.binarize,
            "reverse": BioGaterCheapOpBank.reverse
        }
        self.op_names = list(self.ops.keys())
        self.historical_gate_weights = {op: [] for op in self.op_names}

    def compute_gate_logits(self, x: np.ndarray) -> dict:
        var_x = float(np.var(x))
        mean_x = float(np.mean(x))
        grad_estimate = float(np.mean(np.abs(np.diff(x))))
        
        logits = {
            "std_norm": 2.5 + var_x * 0.5,
            "scale_large": 1.8 + (1.0 / (1.0 + var_x)),
            "sign": 1.2 + grad_estimate * 2.0,
            "binarize": 0.8 + abs(mean_x),
            "reverse": 0.5 + float(np.max(x) - np.min(x)) * 0.2
        }
        
        exp_vals = {k: np.exp(v) for k, v in logits.items()}
        sum_exp = sum(exp_vals.values())
        return {k: v / sum_exp for k, v in exp_vals.items()}

    def compute_gads(self, gate_weights: dict) -> float:
        """
        Gated Activation Diversity Score (GADS) - Eq. (5.14):
        G = - sum_i p_hat_i * log(p_hat_i)
        """
        weights = np.array(list(gate_weights.values()))
        weights = weights / np.sum(weights)
        entropy = -np.sum(weights * np.log(weights + 1e-9))
        return float(entropy)

    def compute_ece(self, confidences: list, accuracies: list, num_bins: int = 10) -> float:
        """
        Expected Calibration Error (ECE) - Eq. (5.11):
        ECE = sum_{b=1}^B (n_b / N) | acc(b) - conf(b) |
        """
        bins = np.linspace(0.0, 1.0, num_bins + 1)
        ece = 0.0
        total = len(confidences)
        if total == 0:
            return 0.0
            
        for i in range(num_bins):
            bin_lower, bin_upper = bins[i], bins[i+1]
            in_bin = [j for j, c in enumerate(confidences) if bin_lower <= c < bin_upper]
            if len(in_bin) > 0:
                bin_acc = np.mean([accuracies[j] for j in in_bin])
                bin_conf = np.mean([confidences[j] for j in in_bin])
                ece += (len(in_bin) / total) * abs(bin_acc - bin_conf)
                
        return float(ece)

    def compute_energy_per_image(self, gpu_power_watts: float, t_step_sec: float, batch_size: int, num_gpus: int) -> float:
        """
        Calculates HPC Energy/Image (Eq. 5.16):
        Energy/Image = (Power * T_step) / (B * P)
        """
        return (gpu_power_watts * t_step_sec) / (batch_size * num_gpus)

    def process(self, input_patch: np.ndarray) -> dict:
        gate_weights = self.compute_gate_logits(input_patch)
        for op, w in gate_weights.items():
            self.historical_gate_weights[op].append(w)
            
        sorted_ops = sorted(gate_weights.items(), key=lambda item: item[1], reverse=True)
        active_ops = sorted_ops[:self.top_k]
        
        output_patch = input_patch.copy()
        transformation_audit = []
        
        for op_name, weight in active_ops:
            op_fn = self.ops[op_name]
            transformed = op_fn(input_patch)
            output_patch += weight * transformed
            transformation_audit.append({
                "op_name": op_name,
                "gate_weight": float(weight),
                "biological_role": self.get_op_description(op_name)
            })
            
        gads_score = self.compute_gads(gate_weights)
        
        return {
            "output_patch": output_patch,
            "gate_weights": gate_weights,
            "active_ops": transformation_audit,
            "GADS": gads_score
        }

    def get_op_description(self, op_name: str) -> str:
        descriptions = {
            "std_norm": "Stain normalizer (mitigates inter-lab color shifts)",
            "scale_large": "Contrast amplifier (highlights nuclear atypia)",
            "sign": "Edge polarity detector (extracts glandular boundaries)",
            "binarize": "Morphological discretizer (discrete cellular maps)",
            "reverse": "Texture polarity shifter (sub-surface gland details)"
        }
        return descriptions.get(op_name, "Custom operation")

    # --- EXACT SOTA BASELINE BENCHMARK DATA FROM REPORT (Chapter 9.5 & 9.6) ---
    @staticmethod
    def get_table_9_6_colorectal_histology_sota() -> dict:
        """Table 9.6: Performance comparison on colorectal histology dataset."""
        return {
            "title": "Table 9.6: Colorectal Histology Dataset SOTA Comparison",
            "rows": [
                {"model": "RandomOp Mixer", "accuracy_pct": 92.8, "ece": 0.058, "energy_per_image_j": 0.82},
                {"model": "ConvMixer (static)", "accuracy_pct": 94.3, "ece": 0.046, "energy_per_image_j": 0.67},
                {"model": "Pruned ResNet-18", "accuracy_pct": 92.5, "ece": 0.063, "energy_per_image_j": 0.57},
                {"model": "HistoDyn::BioGater (Ours)", "accuracy_pct": 96.2, "ece": 0.021, "energy_per_image_j": 0.51}
            ]
        }

    @staticmethod
    def get_table_9_7_polypgen_sota() -> dict:
        """Table 9.7: Performance comparison on the PolypGen dataset."""
        return {
            "title": "Table 9.7: PolypGen Colonoscopic Dataset SOTA Comparison",
            "rows": [
                {"model": "RandomOp Mixer", "accuracy_pct": 91.4, "ece": 0.061, "energy_per_image_j": 0.88},
                {"model": "ConvMixer (static)", "accuracy_pct": 93.2, "ece": 0.049, "energy_per_image_j": 0.72},
                {"model": "Pruned ResNet-18", "accuracy_pct": 92.5, "ece": 0.055, "energy_per_image_j": 0.63},
                {"model": "HistoDyn::BioGater (Ours)", "accuracy_pct": 95.8, "ece": 0.024, "energy_per_image_j": 0.54}
            ]
        }

    @staticmethod
    def get_table_9_8_cervical_cytology_sota() -> dict:
        """Table 9.8: Performance comparison on the cervical cytology dataset (Herlev Pap smear)."""
        return {
            "title": "Table 9.8: Cervical Cytology Dataset SOTA Comparison",
            "rows": [
                {"model": "RandomOp Mixer", "accuracy_pct": 89.7, "ece": 0.068, "energy_per_image_j": 0.85},
                {"model": "ConvMixer (static)", "accuracy_pct": 91.5, "ece": 0.052, "energy_per_image_j": 0.70},
                {"model": "Pruned ResNet-18", "accuracy_pct": 90.8, "ece": 0.059, "energy_per_image_j": 0.61},
                {"model": "HistoDyn::BioGater (Ours)", "accuracy_pct": 94.3, "ece": 0.027, "energy_per_image_j": 0.52}
            ]
        }

    @staticmethod
    def get_table_9_9_gads_diversity_ranking() -> dict:
        """Table 9.9: GADS comparison across models (higher = more diversity)."""
        return {
            "title": "Table 9.9: GADS Diversity Ranking Across Models",
            "rows": [
                {"model": "RandomOp Mixer", "GADS": 2.91},
                {"model": "ConvMixer (static)", "GADS": 1.87},
                {"model": "HistoDyn::BioGater (Ours)", "GADS": 3.22}
            ]
        }

    @staticmethod
    def get_figure_9_7_biogater_ablation() -> dict:
        """Figure 9.7: Ablation study of HistoDyn::BioGater architectural components."""
        return {
            "title": "Figure 9.7: HistoDyn::BioGater Component Ablation Study",
            "rows": [
                {"configuration": "Full BioGater (All Components)", "accuracy_pct": 96.7},
                {"configuration": "w/o Top-k Dynamic Gating", "accuracy_pct": 94.8},
                {"configuration": "w/o L1 Regularization", "accuracy_pct": 95.1},
                {"configuration": "w/o Stain Normalization (std_norm)", "accuracy_pct": 93.9},
                {"configuration": "w/o Contrast Amplification (scale_large)", "accuracy_pct": 94.5},
                {"configuration": "w/o Edge Polarity Ops (sign)", "accuracy_pct": 94.1},
                {"configuration": "w/o Exponential Moving Average (EMA)", "accuracy_pct": 95.4}
            ]
        }

    @staticmethod
    def get_table_9_10_voidhistmixer_vs_ml_families() -> dict:
        """Table 9.10: Comparison of VoidHistMixer and other machine learning families on histological dataset."""
        return {
            "title": "Table 9.10: VoidHistMixer vs. Machine Learning Architectural Families",
            "rows": [
                {"model": "VoidHistMixer (Ours)", "accuracy_pct": 98.62, "loss": 0.180, "sensitivity_pct": 98.62, "specificity_pct": 99.80},
                {"model": "MobileNetV3-Small", "accuracy_pct": 85.45, "loss": 0.310, "sensitivity_pct": 85.51, "specificity_pct": 97.92},
                {"model": "EfficientNet-B0", "accuracy_pct": 93.39, "loss": 0.205, "sensitivity_pct": 93.40, "specificity_pct": 99.05},
                {"model": "ViT-Tiny", "accuracy_pct": 90.57, "loss": None, "sensitivity_pct": 90.59, "specificity_pct": 98.65},
                {"model": "MLP-Mixer-Small", "accuracy_pct": 81.71, "loss": None, "sensitivity_pct": 81.76, "specificity_pct": 97.39}
            ]
        }
