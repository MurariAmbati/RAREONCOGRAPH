import React, { useState, useRef } from "react";
import {
  Upload,
  FileText,
  X,
  CheckCircle,
  AlertCircle,
  Loader2,
  File,
  Trash2,
} from "lucide-react";

/* ── types ───────────────────────────────────────────────── */

interface ImportFile {
  id: string;
  name: string;
  size: number;
  type: string;
  status: "pending" | "validating" | "valid" | "invalid" | "importing" | "done";
  errors?: string[];
  sampleCount?: number;
  mutationCount?: number;
}

const ACCEPTED_FORMATS = [".vcf", ".maf", ".tsv", ".csv", ".txt"];

/* ── component ───────────────────────────────────────────── */

export default function BatchImportModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [files, setFiles] = useState<ImportFile[]>([]);
  const [importing, setImporting] = useState(false);
  const [mapping, setMapping] = useState<"auto" | "manual">("auto");
  const fileInputRef = useRef<HTMLInputElement>(null);

  if (!open) return null;

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList) return;
    const newFiles: ImportFile[] = Array.from(fileList).map((f) => ({
      id: `f-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: f.name,
      size: f.size,
      type: f.name.split(".").pop()?.toUpperCase() ?? "Unknown",
      status: "pending",
    }));
    setFiles((prev) => [...prev, ...newFiles]);

    // simulate validation
    setTimeout(() => {
      setFiles((prev) =>
        prev.map((f) => {
          if (f.status !== "pending") return f;
          const ext = f.name.split(".").pop()?.toLowerCase();
          const valid = ACCEPTED_FORMATS.some((fmt) => ext === fmt.slice(1));
          return valid
            ? { ...f, status: "valid" as const, sampleCount: Math.floor(Math.random() * 50) + 5, mutationCount: Math.floor(Math.random() * 200) + 20 }
            : { ...f, status: "invalid" as const, errors: [`Unsupported format: .${ext}`] };
        })
      );
    }, 800);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  };

  const removeFile = (id: string) => setFiles(files.filter((f) => f.id !== id));

  const startImport = () => {
    setImporting(true);
    const validFiles = files.filter((f) => f.status === "valid");
    // simulate import progress
    validFiles.forEach((f, i) => {
      setTimeout(() => {
        setFiles((prev) => prev.map((pf) => (pf.id === f.id ? { ...pf, status: "importing" } : pf)));
      }, i * 600);
      setTimeout(() => {
        setFiles((prev) => prev.map((pf) => (pf.id === f.id ? { ...pf, status: "done" } : pf)));
        if (i === validFiles.length - 1) setImporting(false);
      }, (i + 1) * 600 + 400);
    });
  };

  const validCount = files.filter((f) => f.status === "valid" || f.status === "done").length;
  const doneCount = files.filter((f) => f.status === "done").length;
  const totalSamples = files.reduce((s, f) => s + (f.sampleCount ?? 0), 0);
  const totalMutations = files.reduce((s, f) => s + (f.mutationCount ?? 0), 0);

  const statusIcon = (status: ImportFile["status"]) => {
    switch (status) {
      case "pending":
      case "validating":
        return <Loader2 className="h-4 w-4 text-neutral-400 animate-spin" />;
      case "valid":
        return <CheckCircle className="h-4 w-4 text-neutral-700" />;
      case "invalid":
        return <AlertCircle className="h-4 w-4 text-neutral-900" />;
      case "importing":
        return <Loader2 className="h-4 w-4 text-neutral-900 animate-spin" />;
      case "done":
        return <CheckCircle className="h-4 w-4 text-neutral-900" />;
    }
  };

  return (
    <div className="fixed inset-0 z-[90] flex items-center justify-center" onClick={onClose}>
      <div className="absolute inset-0 bg-black/30" />
      <div
        className="relative w-full max-w-2xl rounded-xl border border-neutral-200 bg-white shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* ── header ───────────────────────────────────── */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-neutral-200">
          <div>
            <h2 className="text-lg font-bold text-neutral-900">Batch Import</h2>
            <p className="text-xs text-neutral-500">Import VCF, MAF, or TSV files with molecular data</p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-neutral-100 transition-colors">
            <X className="h-5 w-5 text-neutral-400" />
          </button>
        </div>

        {/* ── drop zone ────────────────────────────────── */}
        <div className="p-6 space-y-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center justify-center p-8 rounded-lg border-2 border-dashed border-neutral-300 hover:border-neutral-500 bg-neutral-50 cursor-pointer transition-colors"
          >
            <Upload className="h-8 w-8 text-neutral-400 mb-2" />
            <p className="text-sm font-medium text-neutral-700">Drop files here or click to browse</p>
            <p className="text-xs text-neutral-400 mt-1">Accepted: VCF, MAF, TSV, CSV &middot; Max 100MB per file</p>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept={ACCEPTED_FORMATS.join(",")}
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />
          </div>

          {/* ── mapping option ─────────────────────────── */}
          <div className="flex items-center gap-4">
            <span className="text-xs font-medium text-neutral-700">Column Mapping:</span>
            {(["auto", "manual"] as const).map((m) => (
              <label key={m} className="flex items-center gap-1.5 text-xs text-neutral-600 cursor-pointer">
                <input
                  type="radio"
                  name="mapping"
                  checked={mapping === m}
                  onChange={() => setMapping(m)}
                  className="h-3.5 w-3.5 border-neutral-300 text-neutral-900 focus:ring-neutral-900"
                />
                {m === "auto" ? "Auto-detect" : "Manual mapping"}
              </label>
            ))}
          </div>

          {/* ── file list ──────────────────────────────── */}
          {files.length > 0 && (
            <div className="space-y-2 max-h-60 overflow-y-auto">
              {files.map((f) => (
                <div
                  key={f.id}
                  className={`flex items-center gap-3 p-3 rounded-lg border transition-colors ${
                    f.status === "invalid" ? "border-neutral-300 bg-neutral-50" : "border-neutral-200"
                  }`}
                >
                  {statusIcon(f.status)}
                  <File className="h-4 w-4 text-neutral-400 flex-shrink-0" />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-neutral-900 truncate">{f.name}</p>
                    <p className="text-[10px] text-neutral-500">
                      {(f.size / 1024).toFixed(1)} KB &middot; {f.type}
                      {f.sampleCount != null && <> &middot; {f.sampleCount} samples &middot; {f.mutationCount} mutations</>}
                      {f.errors?.map((err, i) => (
                        <span key={i} className="text-neutral-700 font-medium"> &middot; {err}</span>
                      ))}
                    </p>
                  </div>
                  {f.status !== "importing" && f.status !== "done" && (
                    <button onClick={() => removeFile(f.id)} className="p-1 rounded hover:bg-neutral-100 transition-colors">
                      <Trash2 className="h-3.5 w-3.5 text-neutral-400" />
                    </button>
                  )}
                  {f.status === "done" && (
                    <span className="text-[10px] font-medium text-neutral-900 bg-neutral-100 px-2 py-0.5 rounded-full">Imported</span>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* ── summary ────────────────────────────────── */}
          {files.length > 0 && (
            <div className="flex items-center gap-6 p-3 rounded-lg bg-neutral-50 border border-neutral-200 text-xs">
              <span className="text-neutral-500">
                <span className="font-semibold text-neutral-900">{files.length}</span> files
              </span>
              <span className="text-neutral-500">
                <span className="font-semibold text-neutral-900">{validCount}</span> valid
              </span>
              <span className="text-neutral-500">
                <span className="font-semibold text-neutral-900">{totalSamples}</span> samples
              </span>
              <span className="text-neutral-500">
                <span className="font-semibold text-neutral-900">{totalMutations}</span> mutations
              </span>
              {doneCount > 0 && (
                <span className="text-neutral-500">
                  <span className="font-semibold text-neutral-900">{doneCount}</span> imported
                </span>
              )}
            </div>
          )}
        </div>

        {/* ── footer ───────────────────────────────────── */}
        <div className="flex items-center justify-end gap-3 px-6 py-4 border-t border-neutral-200 bg-neutral-50">
          <button
            onClick={onClose}
            className="px-4 py-2 text-sm text-neutral-700 hover:text-neutral-900 transition-colors"
          >
            Cancel
          </button>
          <button
            onClick={startImport}
            disabled={validCount === 0 || importing}
            className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 disabled:opacity-50 transition-colors"
          >
            {importing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Importing…
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                Import {validCount} file{validCount !== 1 ? "s" : ""}
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
