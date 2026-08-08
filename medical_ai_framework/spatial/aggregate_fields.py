"""
Spatial Intelligence: Aggregate Computational Fields and Consensus Mechanisms
Section 6.3 of Drd. Diogen Babuc (2026) report.

Implements the Base-Comet-Infero spatial consensus pipeline:
1. Base stage: Local patch evidence extraction e_i.
2. Comet field exchange stage: Iterative neighbor communication (Exchange Calculus - Eq. 6.2):
   x_i^{(t+1)} = (1 - alpha) * e_i + alpha * sum_{j in N(i)} w_{ij} * x_j^{(t)}
3. Infero consensus stage: Stable equilibrium field (Eq. 6.3):
   x_i^{(*)} = lim_{t -> infinity} x_i^{(t)}
"""

import numpy as np

class AggregateFieldConsensus:
    def __init__(self, grid_rows: int = 5, grid_cols: int = 5, alpha: float = 0.4):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.alpha = alpha
        self.num_nodes = grid_rows * grid_cols
        self.adjacency_matrix = self._build_grid_adjacency()

    def _build_grid_adjacency(self) -> np.ndarray:
        """Builds normalized 8-neighbor adjacency matrix w_ij."""
        A = np.zeros((self.num_nodes, self.num_nodes))
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                idx = r * self.grid_cols + c
                neighbors = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols:
                            n_idx = nr * self.grid_cols + nc
                            neighbors.append(n_idx)
                for n_idx in neighbors:
                    A[idx, n_idx] = 1.0 / len(neighbors)
        return A

    def run_field_consensus(self, base_evidence: np.ndarray, max_iterations: int = 15, tol: float = 1e-4) -> dict:
        """
        Executes Comet field exchange iterations until Infero equilibrium convergence.
        """
        e = base_evidence.copy()
        x_t = base_evidence.copy()
        history = [x_t.copy()]
        
        converged_iter = max_iterations
        for t in range(max_iterations):
            # Comet Exchange Calculus update step (Eq. 6.2)
            neighbor_sum = np.dot(self.adjacency_matrix, x_t)
            x_next = (1.0 - self.alpha) * e + self.alpha * neighbor_sum
            
            diff = np.max(np.abs(x_next - x_t))
            x_t = x_next
            history.append(x_t.copy())
            
            if diff < tol:
                converged_iter = t + 1
                break
                
        # Infero field equilibrium x_i^{(*)}
        infero_field = x_t
        
        # Calculate Spatial Coherence (SC) & Uncertainty Reduction (UR)
        initial_std = float(np.std(base_evidence))
        final_std = float(np.std(infero_field))
        uncertainty_reduction = (initial_std - final_std) / (initial_std + 1e-8)
        
        # Spatial Coherence (SC): smoothness across neighboring nodes
        neighbor_diffs = []
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if self.adjacency_matrix[i, j] > 0:
                    neighbor_diffs.append(abs(infero_field[i] - infero_field[j]))
        spatial_coherence = 1.0 / (1.0 + float(np.mean(neighbor_diffs)))
        
        return {
            "base_evidence": base_evidence.reshape(self.grid_rows, self.grid_cols).tolist(),
            "infero_field": infero_field.reshape(self.grid_rows, self.grid_cols).tolist(),
            "iterations_to_convergence": converged_iter,
            "uncertainty_reduction_UR": float(uncertainty_reduction),
            "spatial_coherence_SC": float(spatial_coherence),
            "trajectory": [h.reshape(self.grid_rows, self.grid_cols).tolist() for h in history]
        }
