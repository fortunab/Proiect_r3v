"""
SeF-MedFusion-Uproot: Ontological Representation and TNM Clinical Staging
Section 7.2 of Drd. Diogen Babuc (2026) report.

Implements TNM staging inference:
    TNM = f(y_hat, c, m)
where y_hat is predicted class, c is confidence score, and m is morphological feature severity.
"""

class TNMOntologyEngine:
    def __init__(self):
        self.ontology_graph_nodes = []

    def infer_tnm_staging(self, class_name: str, confidence: float, morphological_severity: float) -> dict:
        """
        Maps prediction y_hat, confidence c, and severity m to formal TNM staging.
        """
        c_lower = class_name.lower()
        
        # Primary Tumor (T)
        if any(kw in c_lower for kw in ["normal", "benign", "background", "empty"]):
            T = "T0"
            T_desc = "No evidence of primary tumor / benign tissue"
        elif any(kw in c_lower for kw in ["lsil", "cin1", "polyp", "debris"]):
            if morphological_severity < 0.3:
                T = "T1a"
                T_desc = "Microscopic superficial lesion"
            else:
                T = "T1b"
                T_desc = "Localized lesion confined to mucosa/submucosa"
        elif any(kw in c_lower for kw in ["hsil", "cin2", "cin3", "complex stroma"]):
            if morphological_severity < 0.6:
                T = "T2"
                T_desc = "Lesion extending into muscularis propria"
            else:
                T = "T3"
                T_desc = "Lesion invading subserosa"
        elif any(kw in c_lower for kw in ["carcinoma", "adenocarcinoma", "tumour epithelium"]):
            if morphological_severity > 0.7:
                T = "T4"
                T_desc = "Advanced carcinoma invading adjacent organ/peritoneum"
            else:
                T = "T3"
                T_desc = "Invasive carcinoma through muscular wall"
        else:
            T = "T1"
            T_desc = "Early stage localized lesion"

        # Regional Lymph Nodes (N)
        if T in ["T0", "T1a"]:
            N = "N0"
            N_desc = "No regional lymph node metastasis"
        elif T in ["T1b", "T2"]:
            N = "N0" if confidence > 0.85 else "N1a"
            N_desc = "Metastasis in 1 regional lymph node" if N == "N1a" else "No regional lymph node metastasis"
        else:
            N = "N1b" if morphological_severity < 0.75 else "N2"
            N_desc = "Metastasis in 4+ regional lymph nodes" if N == "N2" else "Metastasis in 2-3 regional lymph nodes"

        # Distant Metastasis (M)
        if T == "T4" or (T == "T3" and N == "N2"):
            M = "M1"
            M_desc = "Distant organ metastasis detected"
        else:
            M = "M0"
            M_desc = "No distant metastasis"

        headline = f"{T}{N}{M}"
        
        ontological_annotation = {
            "tnm_headline": headline,
            "T_component": {"code": T, "description": T_desc},
            "N_component": {"code": N, "description": N_desc},
            "M_component": {"code": M, "description": M_desc},
            "provenance": {
                "source_class": class_name,
                "confidence_c": confidence,
                "severity_m": morphological_severity,
                "ontology_uri": f"http://purl.org/medfusion/ontologies/tnm#{headline}"
            }
        }
        
        self.ontology_graph_nodes.append(ontological_annotation)
        return ontological_annotation
