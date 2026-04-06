import React, { Suspense, lazy } from "react";
import { Routes, Route, Navigate } from "react-router-dom";
import Layout from "@/components/layout/Layout";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import { useAppStore } from "@/store/appStore";

/* lazy-loaded pages */
const LoginPage = lazy(() => import("@/pages/LoginPage"));
const Dashboard = lazy(() => import("@/pages/Dashboard"));
const CaseAnalysis = lazy(() => import("@/pages/CaseAnalysis"));
const ConstellationView = lazy(() => import("@/pages/ConstellationView"));
const GraphExplorer = lazy(() => import("@/pages/GraphExplorer"));
const EvidenceExplorer = lazy(() => import("@/pages/EvidenceExplorer"));
const DiseasePackViewer = lazy(() => import("@/pages/DiseasePackViewer"));
const LiteratureSearch = lazy(() => import("@/pages/LiteratureSearch"));
const BenchmarkResults = lazy(() => import("@/pages/BenchmarkResults"));
const SettingsPage = lazy(() => import("@/pages/SettingsPage"));
const AuditLogPage = lazy(() => import("@/pages/AuditLogPage"));
const AdminPage = lazy(() => import("@/pages/AdminPage"));
const DigitalTwinPage = lazy(() => import("@/pages/DigitalTwinPage"));
const DrugSynergyPage = lazy(() => import("@/pages/DrugSynergyPage"));
const VariantEffectPage = lazy(() => import("@/pages/VariantEffectPage"));
const CausalInferencePage = lazy(() => import("@/pages/CausalInferencePage"));
const TransferAnalysisPage = lazy(() => import("@/pages/TransferAnalysisPage"));
const ImmuneProfilePage = lazy(() => import("@/pages/ImmuneProfilePage"));
const MultiOmicsPage = lazy(() => import("@/pages/MultiOmicsPage"));
const ClinicalTrialsPage = lazy(() => import("@/pages/ClinicalTrialsPage"));
const AIChatPage = lazy(() => import("@/pages/AIChatPage"));
const TemporalEvolutionPage = lazy(() => import("@/pages/TemporalEvolutionPage"));
const SingleCellPage = lazy(() => import("@/pages/SingleCellPage"));
const SpatialTranscriptomicsPage = lazy(() => import("@/pages/SpatialTranscriptomicsPage"));
const OntologyBrowserPage = lazy(() => import("@/pages/OntologyBrowserPage"));
const RealWorldEvidencePage = lazy(() => import("@/pages/RealWorldEvidencePage"));
const PathwayExplorerPage = lazy(() => import("@/pages/PathwayExplorerPage"));
const PipelineMonitorPage = lazy(() => import("@/pages/PipelineMonitorPage"));
const FederatedLearningPage = lazy(() => import("@/pages/FederatedLearningPage"));
const ModelManagementPage = lazy(() => import("@/pages/ModelManagementPage"));
const PediatricOncologyPage = lazy(() => import("@/pages/PediatricOncologyPage"));
const DataSourceBrowserPage = lazy(() => import("@/pages/DataSourceBrowserPage"));

const PageFallback = () => (
  <div className="flex items-center justify-center h-[60vh]">
    <LoadingSpinner size="lg" message="Loading…" />
  </div>
);

export default function App() {
  const isAuthenticated = useAppStore((s) => s.isAuthenticated);

  if (!isAuthenticated) {
    return (
      <Suspense fallback={<PageFallback />}>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="*" element={<Navigate to="/login" replace />} />
        </Routes>
      </Suspense>
    );
  }

  return (
    <Layout>
      <Suspense fallback={<PageFallback />}>
        <Routes>
          {/* ── core ─────────────────────────────────── */}
          <Route path="/" element={<Dashboard />} />
          <Route path="/cases" element={<CaseAnalysis />} />
          <Route path="/cases/:caseId" element={<CaseAnalysis />} />
          <Route path="/constellation" element={<ConstellationView />} />
          <Route path="/constellation/:caseId" element={<ConstellationView />} />
          <Route path="/graph" element={<GraphExplorer />} />
          <Route path="/evidence" element={<EvidenceExplorer />} />
          <Route path="/disease-packs" element={<DiseasePackViewer />} />
          <Route path="/literature" element={<LiteratureSearch />} />
          <Route path="/benchmarks" element={<BenchmarkResults />} />
          {/* ── analysis ─────────────────────────────── */}
          <Route path="/digital-twin" element={<DigitalTwinPage />} />
          <Route path="/drug-synergy" element={<DrugSynergyPage />} />
          <Route path="/variant-effect" element={<VariantEffectPage />} />
          <Route path="/causal-inference" element={<CausalInferencePage />} />
          <Route path="/transfer-analysis" element={<TransferAnalysisPage />} />
          <Route path="/immune-profile" element={<ImmuneProfilePage />} />
          <Route path="/multi-omics" element={<MultiOmicsPage />} />
          <Route path="/pathways" element={<PathwayExplorerPage />} />
          {/* ── omics ────────────────────────────────── */}
          <Route path="/temporal-evolution" element={<TemporalEvolutionPage />} />
          <Route path="/single-cell" element={<SingleCellPage />} />
          <Route path="/spatial-transcriptomics" element={<SpatialTranscriptomicsPage />} />
          {/* ── clinical ─────────────────────────────── */}
          <Route path="/clinical-trials" element={<ClinicalTrialsPage />} />
          <Route path="/ai-chat" element={<AIChatPage />} />
          <Route path="/real-world-evidence" element={<RealWorldEvidencePage />} />
          <Route path="/pediatric-oncology" element={<PediatricOncologyPage />} />
          {/* ── data & admin ─────────────────────────── */}
          <Route path="/ontology-browser" element={<OntologyBrowserPage />} />
          <Route path="/data-sources" element={<DataSourceBrowserPage />} />
          <Route path="/pipeline-monitor" element={<PipelineMonitorPage />} />
          <Route path="/federated-learning" element={<FederatedLearningPage />} />
          <Route path="/model-management" element={<ModelManagementPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/audit-log" element={<AuditLogPage />} />
          <Route path="/admin" element={<AdminPage />} />
          {/* ── fallback ─────────────────────────────── */}
          <Route path="/login" element={<Navigate to="/" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  );
}
