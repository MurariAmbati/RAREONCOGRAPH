"""
CaseAnalysisPipeline — full analysis workflow for a single patient case.

Steps:
1. resolve_diagnosis  — Map clinical description → DiseaseIdentity
2. extract_biomarkers — Pull mutations, fusions, CNVs from molecular report
3. map_expression     — Map expression data to pathway activity scores
4. build_case_model   — Assemble CaseModel from extracted features
5. project_graph      — Project case onto the knowledge graph
6. find_analogs       — Retrieve analog cancers via multi-view similarity
7. run_transfer       — Transfer knowledge from analogs to the rare case
8. ground_evidence    — Ground transferred hypotheses with evidence
9. synthesize_report  — Generate structured clinical report
"""

from __future__ import annotations

import logging
from typing import Any

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class CaseAnalysisPipeline(BasePipeline):
    """End-to-end analysis workflow for a single patient case."""

    def __init__(
        self,
        *,
        case_data: dict[str, Any] | None = None,
        checkpoint_dir: str | None = "checkpoints/case_analysis",
        **kw: Any,
    ) -> None:
        self._case_data = case_data or {}
        super().__init__(name="case_analysis", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("resolve_diagnosis", self._resolve_diagnosis)
        self.add_step("extract_biomarkers", self._extract_biomarkers, depends_on=["resolve_diagnosis"])
        self.add_step("map_expression", self._map_expression, depends_on=["extract_biomarkers"])
        self.add_step("build_case_model", self._build_case_model,
                       depends_on=["extract_biomarkers", "map_expression"])
        self.add_step("project_graph", self._project_graph, depends_on=["build_case_model"])
        self.add_step("find_analogs", self._find_analogs, depends_on=["project_graph"])
        self.add_step("run_transfer", self._run_transfer, depends_on=["find_analogs"])
        self.add_step("ground_evidence", self._ground_evidence, depends_on=["run_transfer"])
        self.add_step("synthesize_report", self._synthesize_report, depends_on=["ground_evidence"])

    # ------------------------------------------------------------------
    # step implementations
    # ------------------------------------------------------------------

    async def _resolve_diagnosis(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Map clinical diagnosis text to unified DiseaseIdentity."""
        case = ctx.get("case_data", self._case_data)
        diagnosis_text = case.get("diagnosis", "")
        oncotree_code = case.get("oncotree_code", "")
        icd_code = case.get("icd_o_3", "")

        resolved = {
            "primary_name": diagnosis_text,
            "oncotree_code": oncotree_code or None,
            "icd_o_3": icd_code or None,
            "is_rare": case.get("is_rare", True),
            "is_pediatric": case.get("age", 99) < 18,
        }

        # attempt canonical lookup
        if oncotree_code:
            resolved["resolved_via"] = "oncotree_code"
        elif diagnosis_text:
            resolved["resolved_via"] = "text_match"
        else:
            resolved["resolved_via"] = "none"

        ctx["disease_identity"] = resolved
        logger.info("Resolved diagnosis: %s via %s", resolved["primary_name"], resolved["resolved_via"])
        return resolved

    async def _extract_biomarkers(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Extract mutations, fusions, CNVs from input case data."""
        case = ctx.get("case_data", self._case_data)
        molecular = case.get("molecular_profile", {})

        mutations = [
            {"gene": m["gene"], "variant": m.get("variant", ""), "vaf": m.get("vaf", 0.0)}
            for m in molecular.get("mutations", [])
        ]
        fusions = [
            {"gene5": f["gene5"], "gene3": f["gene3"], "frame": f.get("frame", "in_frame")}
            for f in molecular.get("fusions", [])
        ]
        cnvs = [
            {"gene": c["gene"], "type": c.get("type", "amp"), "copies": c.get("copies", 0)}
            for c in molecular.get("cnvs", [])
        ]

        biomarkers = {"mutations": mutations, "fusions": fusions, "cnvs": cnvs}
        ctx["biomarkers"] = biomarkers
        logger.info("Extracted %d mutations, %d fusions, %d CNVs",
                     len(mutations), len(fusions), len(cnvs))
        return biomarkers

    async def _map_expression(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Map gene expression values to pathway activity Z-scores."""
        case = ctx.get("case_data", self._case_data)
        expression = case.get("molecular_profile", {}).get("expression", {})

        # Simplified pathway mapping: group genes by known pathways
        pathway_genes: dict[str, list[str]] = {
            "RTK/RAS": ["EGFR", "KRAS", "BRAF", "NRAS", "ERBB2", "MET", "ALK", "ROS1", "RET"],
            "PI3K/AKT/mTOR": ["PIK3CA", "PTEN", "AKT1", "MTOR", "TSC1", "TSC2"],
            "Cell Cycle": ["CDK4", "CDK6", "CDKN2A", "RB1", "CCND1", "CCNE1"],
            "p53": ["TP53", "MDM2", "MDM4", "ATM", "CHEK2"],
            "Wnt": ["APC", "CTNNB1", "AXIN1", "AXIN2"],
            "Chromatin/SWI-SNF": ["SMARCB1", "SMARCA4", "ARID1A", "EZH2"],
            "DNA Repair": ["BRCA1", "BRCA2", "PALB2", "MLH1", "MSH2", "MSH6"],
        }

        pathway_scores: dict[str, float] = {}
        for pathway, genes in pathway_genes.items():
            values = [expression[g] for g in genes if g in expression]
            if values:
                import math
                mean_val = sum(values) / len(values)
                if len(values) > 1:
                    var = sum((v - mean_val) ** 2 for v in values) / (len(values) - 1)
                    std = math.sqrt(var) if var > 0 else 1.0
                else:
                    std = 1.0
                pathway_scores[pathway] = round(mean_val / std, 4) if std > 0 else 0.0

        ctx["pathway_scores"] = pathway_scores
        ctx["expression_data"] = expression
        logger.info("Computed %d pathway activity scores", len(pathway_scores))
        return {"pathway_scores": pathway_scores}

    async def _build_case_model(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Assemble complete CaseModel from extracted features."""
        disease = ctx.get("disease_identity", {})
        biomarkers = ctx.get("biomarkers", {})
        pathway_scores = ctx.get("pathway_scores", {})
        case = ctx.get("case_data", self._case_data)

        model = {
            "disease_identity": disease,
            "molecular_profile": {
                "mutations": biomarkers.get("mutations", []),
                "fusions": biomarkers.get("fusions", []),
                "cnvs": biomarkers.get("cnvs", []),
                "pathway_scores": pathway_scores,
            },
            "clinical_features": {
                "age": case.get("age"),
                "sex": case.get("sex"),
                "stage": case.get("stage"),
                "grade": case.get("grade"),
                "performance_status": case.get("performance_status"),
            },
            "completeness_score": self._compute_completeness(case, biomarkers),
        }
        ctx["case_model"] = model
        logger.info("Built case model (completeness=%.2f)", model["completeness_score"])
        return model

    async def _project_graph(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Project case model onto the knowledge graph as a local subgraph."""
        model = ctx.get("case_model", {})
        # Build a case-centric subgraph
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        case_id = "current_case"
        nodes.append({"type": "case", "id": case_id})

        disease = model.get("disease_identity", {})
        if disease.get("primary_name"):
            d_id = f"disease_{disease['primary_name']}"
            nodes.append({"type": "disease", "id": d_id, "label": disease["primary_name"]})
            edges.append({"source": case_id, "target": d_id, "type": "diagnosed_as"})

        for mut in model.get("molecular_profile", {}).get("mutations", []):
            gene = mut["gene"]
            nodes.append({"type": "gene", "id": gene, "label": gene})
            edges.append({"source": case_id, "target": gene, "type": "has_biomarker"})

        ctx["case_subgraph"] = {"nodes": nodes, "edges": edges}
        logger.info("Projected case onto graph: %d nodes, %d edges", len(nodes), len(edges))
        return {"nodes": len(nodes), "edges": len(edges)}

    async def _find_analogs(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Find analog cancers via multi-view similarity search."""
        model = ctx.get("case_model", {})
        mutated_genes = {m["gene"] for m in model.get("molecular_profile", {}).get("mutations", [])}
        pathway_scores = model.get("molecular_profile", {}).get("pathway_scores", {})

        # Simplified analog scoring
        candidate_diseases = [
            {"name": "NSCLC", "shared_genes": {"EGFR", "KRAS", "BRAF", "ALK", "ROS1", "MET"}},
            {"name": "Melanoma", "shared_genes": {"BRAF", "NRAS", "KIT", "NF1"}},
            {"name": "CRC", "shared_genes": {"KRAS", "BRAF", "APC", "PIK3CA", "PTEN"}},
            {"name": "GIST", "shared_genes": {"KIT", "PDGFRA"}},
            {"name": "Thyroid", "shared_genes": {"BRAF", "RET", "NTRK1", "NTRK3"}},
            {"name": "Cholangiocarcinoma", "shared_genes": {"IDH1", "IDH2", "FGFR2", "KRAS"}},
            {"name": "Soft Tissue Sarcoma", "shared_genes": {"TP53", "RB1", "CDKN2A", "MDM2"}},
        ]

        analogs: list[dict[str, Any]] = []
        for candidate in candidate_diseases:
            overlap = mutated_genes & candidate["shared_genes"]
            if overlap:
                score = len(overlap) / max(len(mutated_genes | candidate["shared_genes"]), 1)
                analogs.append({
                    "disease": candidate["name"],
                    "similarity": round(score, 4),
                    "shared_genes": sorted(overlap),
                    "analog_type": "pathway" if score > 0.3 else "weak",
                })

        analogs.sort(key=lambda a: a["similarity"], reverse=True)
        ctx["analogs"] = analogs
        logger.info("Found %d analog cancers", len(analogs))
        return {"analog_count": len(analogs), "top_analog": analogs[0] if analogs else None}

    async def _run_transfer(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Run transfer reasoning from analog cancers."""
        analogs = ctx.get("analogs", [])
        hypotheses: list[dict[str, Any]] = []

        for analog in analogs[:5]:  # top 5 analogs
            for gene in analog.get("shared_genes", []):
                hypotheses.append({
                    "gene": gene,
                    "donor_disease": analog["disease"],
                    "hypothesis": f"{gene}-targeted therapy from {analog['disease']} may apply",
                    "confidence": round(analog["similarity"] * 0.8, 4),
                    "analog_type": analog["analog_type"],
                })

        ctx["transfer_hypotheses"] = hypotheses
        logger.info("Generated %d transfer hypotheses", len(hypotheses))
        return {"hypothesis_count": len(hypotheses)}

    async def _ground_evidence(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Ground hypotheses with available evidence."""
        hypotheses = ctx.get("transfer_hypotheses", [])
        grounded: list[dict[str, Any]] = []

        for hyp in hypotheses:
            grounded.append({
                **hyp,
                "evidence_tier": "literature_donor",
                "evidence_count": 0,
                "grounding_status": "pending_review",
            })

        ctx["grounded_hypotheses"] = grounded
        return {"grounded_count": len(grounded)}

    async def _synthesize_report(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Generate structured clinical report."""
        model = ctx.get("case_model", {})
        analogs = ctx.get("analogs", [])
        hypotheses = ctx.get("grounded_hypotheses", [])

        report = {
            "patient_summary": {
                "diagnosis": model.get("disease_identity", {}).get("primary_name", "Unknown"),
                "completeness": model.get("completeness_score", 0),
                "molecular_features": len(model.get("molecular_profile", {}).get("mutations", [])),
            },
            "analog_analysis": {
                "analogs_found": len(analogs),
                "top_analogs": analogs[:3],
            },
            "therapeutic_hypotheses": hypotheses[:10],
            "recommendations": self._generate_recommendations(hypotheses),
        }
        ctx["report"] = report
        logger.info("Synthesized report with %d recommendations", len(report["recommendations"]))
        return report

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_completeness(case: dict, biomarkers: dict) -> float:
        fields = [
            case.get("diagnosis"),
            case.get("age"),
            case.get("sex"),
            case.get("stage"),
            len(biomarkers.get("mutations", [])) > 0,
        ]
        return round(sum(1 for f in fields if f) / len(fields), 3)

    @staticmethod
    def _generate_recommendations(hypotheses: list[dict]) -> list[dict[str, Any]]:
        seen_genes: set[str] = set()
        recs: list[dict[str, Any]] = []
        for hyp in sorted(hypotheses, key=lambda h: h.get("confidence", 0), reverse=True):
            gene = hyp.get("gene", "")
            if gene in seen_genes:
                continue
            seen_genes.add(gene)
            recs.append({
                "gene": gene,
                "recommendation": hyp.get("hypothesis", ""),
                "confidence": hyp.get("confidence", 0),
                "donor": hyp.get("donor_disease", ""),
                "priority": "high" if hyp.get("confidence", 0) > 0.5 else "medium",
            })
            if len(recs) >= 5:
                break
        return recs
