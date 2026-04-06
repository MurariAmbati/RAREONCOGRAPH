import React from "react";
import { Loader2 } from "lucide-react";

interface LoadingSpinnerProps {
  message?: string;
  size?: "sm" | "md" | "lg";
  fullScreen?: boolean;
  className?: string;
}

const sizeMap = { sm: 16, md: 24, lg: 40 } as const;

export default function LoadingSpinner({
  message,
  size = "md",
  fullScreen = false,
  className = "",
}: LoadingSpinnerProps) {
  const spinner = (
    <div className={`flex flex-col items-center justify-center gap-3 ${className}`}>
      <Loader2
        className="animate-spin text-neutral-700"
        size={sizeMap[size]}
        strokeWidth={2.5}
      />
      {message && (
        <p className="text-sm text-neutral-500 animate-pulse">{message}</p>
      )}
    </div>
  );

  if (fullScreen) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-white/80 backdrop-blur-sm">
        {spinner}
      </div>
    );
  }

  return spinner;
}
