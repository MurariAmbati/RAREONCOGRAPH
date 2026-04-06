import React, { useRef, useState } from "react";
import { useFrame } from "@react-three/fiber";
import { Html, Sphere, MeshDistortMaterial } from "@react-three/drei";
import * as THREE from "three";
import type { AnalogType } from "@/api/types";

/* ── analog-type → colour ────────────────────────────────── */
const analogColors: Record<AnalogType, string> = {
  molecular: "#0a0a0a",
  clinical: "#404040",
  pathway: "#525252",
  therapeutic: "#737373",
  epidemiologic: "#262626",
  histologic: "#a3a3a3",
};

interface CancerBodyProps {
  position: [number, number, number];
  name: string;
  analogType: AnalogType;
  similarity: number;       // 0-1  → controls brightness / glow
  evidenceCount: number;    // → controls size
  isCenter?: boolean;
  onClick?: () => void;
}

export default function CancerBody({
  position,
  name,
  analogType,
  similarity,
  evidenceCount,
  isCenter = false,
  onClick,
}: CancerBodyProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const glowRef = useRef<THREE.Mesh>(null);
  const [hovered, setHovered] = useState(false);

  const baseColor = isCenter ? "#0a0a0a" : (analogColors[analogType] ?? "#737373");
  const radius = isCenter
    ? 1.8
    : 0.5 + Math.min(evidenceCount / 30, 1.2);

  /* orbit + gentle pulse */
  useFrame((state) => {
    if (meshRef.current && !isCenter) {
      meshRef.current.rotation.y += 0.003;
    }
    if (glowRef.current) {
      const scale = 1 + Math.sin(state.clock.elapsedTime * 2) * 0.05;
      glowRef.current.scale.setScalar(scale);
    }
  });

  const emissiveIntensity = similarity * 1.5;

  return (
    <group position={position}>
      {/* glow shell */}
      <Sphere ref={glowRef} args={[radius * 1.6, 24, 24]}>
        <meshBasicMaterial
          color={baseColor}
          transparent
          opacity={similarity * 0.12}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </Sphere>

      {/* actual body */}
      <Sphere
        ref={meshRef}
        args={[radius, 32, 32]}
        onClick={(e) => {
          e.stopPropagation();
          onClick?.();
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHovered(true);
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          setHovered(false);
          document.body.style.cursor = "auto";
        }}
      >
        <MeshDistortMaterial
          color={baseColor}
          emissive={baseColor}
          emissiveIntensity={hovered ? emissiveIntensity + 0.5 : emissiveIntensity}
          roughness={0.3}
          metalness={0.6}
          distort={isCenter ? 0.2 : 0.1}
          speed={2}
        />
      </Sphere>

      {/* label */}
      <Html
        center
        distanceFactor={15}
        position={[0, radius + 0.6, 0]}
        style={{ pointerEvents: "none" }}
      >
        <div className="whitespace-nowrap text-center">
          <p
            className={`text-xs font-semibold drop-shadow-lg ${
              hovered ? "text-neutral-900" : "text-neutral-600"
            }`}
            style={{ textShadow: `0 0 8px ${baseColor}` }}
          >
            {name}
          </p>
          {!isCenter && (
            <p className="text-xxs text-neutral-500 mt-0.5">
              {(similarity * 100).toFixed(0)}% · {evidenceCount} ev.
            </p>
          )}
        </div>
      </Html>
    </group>
  );
}
