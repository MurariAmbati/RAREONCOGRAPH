import React from "react";
import type { EvidenceTier } from "@/api/types";

const tierConfig: Record<EvidenceTier, { label: string; className: string }> = {
  I: { label: "Tier I", className: "badge-tier-i" },
  II: { label: "Tier II", className: "badge-tier-ii" },
  III: { label: "Tier III", className: "badge-tier-iii" },
  IV: { label: "Tier IV", className: "badge-tier-iv" },
};

interface TierBadgeProps {
  tier?: EvidenceTier;
  showLabel?: boolean;
  size?: "sm" | "md";
  className?: string;
}

export default function TierBadge({
  tier,
  showLabel = true,
  size = "sm",
  className = "",
}: TierBadgeProps) {
  if (!tier) return null;
  const cfg = tierConfig[tier];
  return (
    <span
      className={`badge ${cfg.className} ${
        size === "md" ? "px-2.5 py-1 text-xs" : ""
      } ${className}`}
      title={`Evidence ${cfg.label}`}
    >
      {showLabel ? cfg.label : tier}
    </span>
  );
}
