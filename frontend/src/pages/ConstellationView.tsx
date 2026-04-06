import React, { useState, useCallback, useMemo } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls, PerspectiveCamera } from "@react-three/drei";
import { useNavigate, useSearchParams } from "react-router-dom";
import StarField from "@/components/constellation/StarField";
import CancerBody from "@/components/constellation/CancerBody";
import ConstellationControls from "@/components/constellation/ConstellationControls";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import { useTransferAnalysis, useCase } from "@/api/hooks";
import { useAppStore } from "@/store/appStore";
import type { AnalogType, AnalogResult } from "@/api/types";

/* ── Demo analog data for constellation ──────────────────── */
const DEMO_ANALOGS: AnalogResult[] = [
  { disease: { name: "cholangiocarcinoma", display_name: "Cholangiocarcinoma", oncotree_code: "CHOL" }, analog_type: "molecular", similarity_score: 0.81, evidence_count: 42, confidence: 0.88, rationale: "Shared KRAS/BRAF pathway and biliary origin" },
  { disease: { name: "hepatocellular_carcinoma", display_name: "Hepatocellular Carcinoma", oncotree_code: "HCC" }, analog_type: "pathway", similarity_score: 0.72, evidence_count: 35, confidence: 0.79, rationale: "CTNNB1/Wnt pathway activation and IGF signaling" },
  { disease: { name: "endometrial_carcinoma", display_name: "Endometrial Carcinoma", oncotree_code: "UCEC" }, analog_type: "clinical", similarity_score: 0.65, evidence_count: 28, confidence: 0.72, rationale: "TP53 pathway and hormonal microenvironment" },
  { disease: { name: "pancreatic_adenocarcinoma", display_name: "Pancreatic Adenocarcinoma", oncotree_code: "PAAD" }, analog_type: "molecular", similarity_score: 0.78, evidence_count: 56, confidence: 0.85, rationale: "Shared embryological origin and KRAS/TGF-β signaling" },
  { disease: { name: "ovarian_serous", display_name: "Ovarian Serous Carcinoma", oncotree_code: "HGSC" }, analog_type: "therapeutic", similarity_score: 0.74, evidence_count: 31, confidence: 0.80, rationale: "TP53-driven, platinum sensitivity, Müllerian origin" },
  { disease: { name: "cutaneous_melanoma", display_name: "Cutaneous Melanoma", oncotree_code: "SKCM" }, analog_type: "molecular", similarity_score: 0.45, evidence_count: 18, confidence: 0.55, rationale: "Melanocyte origin but distinct driver landscape" },
  { disease: { name: "renal_clear_cell", display_name: "Renal Clear Cell Carcinoma", oncotree_code: "KIRC" }, analog_type: "pathway", similarity_score: 0.69, evidence_count: 24, confidence: 0.76, rationale: "VHL/HIF pathway and pseudohypoxia" },
  { disease: { name: "lung_squamous", display_name: "Lung Squamous Cell", oncotree_code: "LUSC" }, analog_type: "histologic", similarity_score: 0.58, evidence_count: 15, confidence: 0.64, rationale: "Squamous differentiation features" },
  { disease: { name: "colorectal_carcinoma", display_name: "Colorectal Carcinoma", oncotree_code: "COAD" }, analog_type: "molecular", similarity_score: 0.62, evidence_count: 48, confidence: 0.71, rationale: "KRAS/BRAF pathway, microsatellite instability" },
  { disease: { name: "gastric_carcinoma", display_name: "Gastric Carcinoma", oncotree_code: "STAD" }, analog_type: "therapeutic", similarity_score: 0.55, evidence_count: 22, confidence: 0.63, rationale: "PD-L1 expression, checkpoint inhibitor response" },
];

/* ── helpers ─────────────────────────────────────────────── */

function analogToPosition(
  index: number,
  total: number,
  similarity: number,
): [number, number, number] {
  const angleStep = (2 * Math.PI) / Math.max(total, 1);
  const angle = index * angleStep;
  const distance = 3 + (1 - similarity) * 12;
  const yOffset = (Math.random() - 0.5) * 3;
  return [
    Math.cos(angle) * distance,
    yOffset,
    Math.sin(angle) * distance,
  ];
}

/* zoom helper – used inside Canvas context */
function CameraController({
  zoom,
  resetTrigger,
}: {
  zoom: number;
  resetTrigger: number;
}) {
  const { camera } = useThree();
  React.useEffect(() => {
    camera.position.setLength(20 / zoom);
  }, [zoom, camera]);
  React.useEffect(() => {
    camera.position.set(0, 8, 18);
    camera.lookAt(0, 0, 0);
  }, [resetTrigger, camera]);
  return null;
}

/* ── main page ───────────────────────────────────────────── */

export default function ConstellationView() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const selectedCase = useAppStore((s) => s.selectedCase);
  const caseId = searchParams.get("caseId") ?? selectedCase?.id ?? "";

  const { data: caseData } = useCase(caseId);
  const { data: transferData, isLoading } = useTransferAnalysis(caseId, {
    enabled: !!caseId,
  });

  /* ── local state ───────────────────────────────────── */
  const [similarityThreshold, setSimilarityThreshold] = useState(0.1);
  const [activeTypes, setActiveTypes] = useState<Set<AnalogType>>(
    new Set(["molecular", "clinical", "pathway", "therapeutic", "epidemiologic", "histologic"]),
  );
  const [autoRotate, setAutoRotate] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [resetCounter, setResetCounter] = useState(0);

  const toggleType = useCallback((t: AnalogType) => {
    setActiveTypes((prev) => {
      const next = new Set(prev);
      next.has(t) ? next.delete(t) : next.add(t);
      return next;
    });
  }, []);

  /* ── filter analogs ────────────────────────────────── */
  const isDemo = !transferData?.analogs?.length;
  const sourceAnalogs = transferData?.analogs?.length ? transferData.analogs : DEMO_ANALOGS;

  const filteredAnalogs: AnalogResult[] = useMemo(() => {
    return sourceAnalogs.filter(
      (a) =>
        (a.similarity_score ?? 0) >= similarityThreshold && (a.analog_type ? activeTypes.has(a.analog_type) : true),
    );
  }, [sourceAnalogs, similarityThreshold, activeTypes]);

  const centerLabel = caseData?.disease?.display_name ?? (isDemo ? "Adrenocortical Carcinoma (Demo)" : "Rare Cancer");

  /* ── no case selected — still show demo constellation ───── */
  if (isLoading && !isDemo) {
    return <LoadingSpinner message="Computing constellation…" fullScreen />;
  }

  return (
    <div className="relative h-[calc(100vh-8rem)] rounded-xl overflow-hidden border border-neutral-200">
      <ErrorBoundary>
        {/* controls overlay */}
        <ConstellationControls
          similarityThreshold={similarityThreshold}
          onSimilarityChange={setSimilarityThreshold}
          activeTypes={activeTypes}
          onToggleType={toggleType}
          onResetCamera={() => setResetCounter((c) => c + 1)}
          onZoomIn={() => setZoom((z) => Math.min(z + 0.2, 3))}
          onZoomOut={() => setZoom((z) => Math.max(z - 0.2, 0.3))}
          autoRotate={autoRotate}
          onToggleAutoRotate={() => setAutoRotate((v) => !v)}
          analogCount={filteredAnalogs.length}
        />

        {/* 3D scene */}
        <Canvas className="!bg-white">
          <PerspectiveCamera makeDefault position={[0, 8, 18]} fov={55} />
          <CameraController zoom={zoom} resetTrigger={resetCounter} />

          <ambientLight intensity={0.15} />
          <pointLight position={[0, 0, 0]} intensity={2} color="#666666" />
          <pointLight position={[10, 10, 10]} intensity={0.4} />

          <OrbitControls
            enableDamping
            dampingFactor={0.08}
            autoRotate={autoRotate}
            autoRotateSpeed={0.4}
            minDistance={5}
            maxDistance={50}
          />

          <StarField count={3000} radius={100} />

          {/* center body – the rare cancer */}
          <CancerBody
            position={[0, 0, 0]}
            name={centerLabel}
            analogType="molecular"
            similarity={1}
            evidenceCount={0}
            isCenter
          />

          {/* analog bodies */}
          {filteredAnalogs.map((analog, i) => (
            <CancerBody
              key={analog.disease?.name ?? `analog-${i}`}
              position={analogToPosition(i, filteredAnalogs.length, analog.similarity_score ?? 0.5)}
              name={analog.disease?.display_name ?? "Unknown"}
              analogType={analog.analog_type ?? "molecular"}
              similarity={analog.similarity_score ?? 0.5}
              evidenceCount={analog.evidence_count ?? 0}
              onClick={() =>
                navigate(
                  `/evidence?disease=${encodeURIComponent(analog.disease?.name ?? "")}`,
                )
              }
            />
          ))}
        </Canvas>

        {/* info footer */}
        <div className="absolute bottom-4 right-4 z-20 rounded-lg bg-white/80 backdrop-blur-md border border-neutral-200 px-4 py-2 text-xs text-neutral-500">
          Click an analog to explore evidence · Scroll to zoom · Drag to rotate
        </div>
      </ErrorBoundary>
    </div>
  );
}
