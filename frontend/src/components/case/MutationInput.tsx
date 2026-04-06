import React, { useState, useRef, useCallback } from "react";
import { Dna, AlertCircle, CheckCircle, ClipboardPaste, Plus, Trash2, X } from "lucide-react";

interface MutationEntry {
  gene: string;
  variant: string;
  hgvs_p: string;
  hgvs_c: string;
  vaf: string;
  classification: string;
}

interface MutationInputProps {
  value: MutationEntry[];
  onChange: (mutations: MutationEntry[]) => void;
  maxEntries?: number;
}

const emptyEntry: MutationEntry = {
  gene: "",
  variant: "",
  hgvs_p: "",
  hgvs_c: "",
  vaf: "",
  classification: "",
};

/* simple HGVS protein regex */
const hgvsProteinRegex = /^p\.([A-Z][a-z]{2})\d+([A-Z][a-z]{2}|[*=])$/;
const hgvsCodingRegex = /^c\.\d+[ACGT]>[ACGT]$/;

function validateHgvs(value: string, type: "p" | "c"): boolean {
  if (!value) return true; // optional
  return type === "p" ? hgvsProteinRegex.test(value) : hgvsCodingRegex.test(value);
}

export default function MutationInput({
  value,
  onChange,
  maxEntries = 200,
}: MutationInputProps) {
  const [pasteMode, setPasteMode] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [pasteError, setPasteError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const update = useCallback(
    (index: number, field: keyof MutationEntry, val: string) => {
      const next = [...value];
      next[index] = { ...next[index], [field]: val };
      onChange(next);
    },
    [value, onChange],
  );

  const addRow = () => {
    if (value.length >= maxEntries) return;
    onChange([...value, { ...emptyEntry }]);
  };

  const removeRow = (index: number) => {
    onChange(value.filter((_, i) => i !== index));
  };

  /* ── batch paste parser (VCF / MAF / TSV) ──────────── */
  const handlePaste = () => {
    setPasteError(null);
    const lines = pasteText.trim().split("\n").filter(Boolean);
    const parsed: MutationEntry[] = [];

    for (const line of lines) {
      if (line.startsWith("#")) continue; // skip headers
      const cols = line.split("\t");

      if (cols.length >= 2) {
        parsed.push({
          gene: cols[0].trim(),
          variant: cols[1]?.trim() ?? "",
          hgvs_p: cols[2]?.trim() ?? "",
          hgvs_c: cols[3]?.trim() ?? "",
          vaf: cols[4]?.trim() ?? "",
          classification: cols[5]?.trim() ?? "",
        });
      } else {
        /* try comma-separated */
        const commaCols = line.split(",");
        if (commaCols.length >= 2) {
          parsed.push({
            gene: commaCols[0].trim(),
            variant: commaCols[1]?.trim() ?? "",
            hgvs_p: commaCols[2]?.trim() ?? "",
            hgvs_c: commaCols[3]?.trim() ?? "",
            vaf: commaCols[4]?.trim() ?? "",
            classification: commaCols[5]?.trim() ?? "",
          });
        }
      }
    }

    if (parsed.length === 0) {
      setPasteError(
        "No valid rows found. Use tab- or comma-separated: Gene, Variant, HGVSp, HGVSc, VAF, Classification",
      );
      return;
    }

    if (value.length + parsed.length > maxEntries) {
      setPasteError(`Would exceed max ${maxEntries} entries.`);
      return;
    }

    onChange([...value, ...parsed]);
    setPasteText("");
    setPasteMode(false);
  };

  return (
    <div className="flex flex-col gap-3">
      {/* header */}
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-semibold text-neutral-700 flex items-center gap-2">
        <Dna className="h-4 w-4 text-neutral-700" />
          Mutations
          <span className="text-xxs text-neutral-500 font-normal">({value.length})</span>
        </h4>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setPasteMode(!pasteMode)}
            className="btn-ghost text-xs"
          >
            <ClipboardPaste className="h-3.5 w-3.5" />
            Batch paste
          </button>
          <button onClick={addRow} className="btn-ghost text-xs" disabled={value.length >= maxEntries}>
            <Plus className="h-3.5 w-3.5" /> Add row
          </button>
        </div>
      </div>

      {/* batch paste area */}
      {pasteMode && (
        <div className="card flex flex-col gap-2 bg-neutral-50">
          <div className="flex items-center justify-between">
            <p className="text-xs text-neutral-500">
              Paste tab- or comma-separated data (Gene, Variant, HGVSp, HGVSc, VAF,
              Class)
            </p>
            <button onClick={() => setPasteMode(false)} className="btn-ghost p-1">
              <X className="h-4 w-4" />
            </button>
          </div>
          <textarea
            ref={textareaRef}
            rows={5}
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            className="input-field font-mono text-xs"
            placeholder={`BRAF\tV600E\tp.Val600Glu\tc.1799T>A\t0.45\tPathogenic\nKRAS\tG12D\tp.Gly12Asp\t\t0.30\t`}
          />
          {pasteError && (
            <p className="text-xs text-neutral-500 flex items-center gap-1">
              <AlertCircle className="h-3 w-3" /> {pasteError}
            </p>
          )}
          <button onClick={handlePaste} className="btn-primary self-end text-xs">
            Import rows
          </button>
        </div>
      )}

      {/* table header */}
      {value.length > 0 && (
        <div className="grid grid-cols-[1fr_1fr_1fr_1fr_80px_120px_32px] gap-2 text-xxs font-semibold uppercase tracking-wider text-neutral-500 px-1">
          <span>Gene *</span>
          <span>Variant *</span>
          <span>HGVS (p.)</span>
          <span>HGVS (c.)</span>
          <span>VAF</span>
          <span>Classification</span>
          <span />
        </div>
      )}

      {/* rows */}
      <div className="flex flex-col gap-1.5 max-h-[400px] overflow-y-auto">
        {value.map((mut, i) => {
          const pValid = validateHgvs(mut.hgvs_p, "p");
          const cValid = validateHgvs(mut.hgvs_c, "c");
          return (
            <div
              key={i}
              className="grid grid-cols-[1fr_1fr_1fr_1fr_80px_120px_32px] gap-2 items-center"
            >
              <input
                value={mut.gene}
                onChange={(e) => update(i, "gene", e.target.value)}
                className="input-field text-xs py-1.5"
                placeholder="BRAF"
              />
              <input
                value={mut.variant}
                onChange={(e) => update(i, "variant", e.target.value)}
                className="input-field text-xs py-1.5"
                placeholder="V600E"
              />
              <div className="relative">
                <input
                  value={mut.hgvs_p}
                  onChange={(e) => update(i, "hgvs_p", e.target.value)}
                  className={`input-field text-xs py-1.5 pr-6 ${
                    !pValid ? "border-neutral-500 focus:ring-neutral-500" : ""
                  }`}
                  placeholder="p.Val600Glu"
                />
                {mut.hgvs_p && (
                  <span className="absolute right-1.5 top-1/2 -translate-y-1/2">
                    {pValid ? (
                      <CheckCircle className="h-3 w-3 text-neutral-700" />
                    ) : (
                      <AlertCircle className="h-3 w-3 text-neutral-400" />
                    )}
                  </span>
                )}
              </div>
              <div className="relative">
                <input
                  value={mut.hgvs_c}
                  onChange={(e) => update(i, "hgvs_c", e.target.value)}
                  className={`input-field text-xs py-1.5 pr-6 ${
                    !cValid ? "border-neutral-500 focus:ring-neutral-500" : ""
                  }`}
                  placeholder="c.1799T>A"
                />
                {mut.hgvs_c && (
                  <span className="absolute right-1.5 top-1/2 -translate-y-1/2">
                    {cValid ? (
                      <CheckCircle className="h-3 w-3 text-neutral-700" />
                    ) : (
                      <AlertCircle className="h-3 w-3 text-neutral-400" />
                    )}
                  </span>
                )}
              </div>
              <input
                value={mut.vaf}
                onChange={(e) => update(i, "vaf", e.target.value)}
                className="input-field text-xs py-1.5"
                placeholder="0.45"
                type="number"
                step="0.01"
                min="0"
                max="1"
              />
              <select
                value={mut.classification}
                onChange={(e) => update(i, "classification", e.target.value)}
                className="input-field text-xs py-1.5"
              >
                <option value="">—</option>
                <option value="Pathogenic">Pathogenic</option>
                <option value="Likely Pathogenic">Likely Pathogenic</option>
                <option value="VUS">VUS</option>
                <option value="Likely Benign">Likely Benign</option>
                <option value="Benign">Benign</option>
              </select>
              <button
                onClick={() => removeRow(i)}
                className="btn-ghost p-1 text-neutral-400 hover:text-neutral-600"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>

      {value.length === 0 && (
        <p className="text-xs text-neutral-500 text-center py-6">
          No mutations added yet. Click "Add row" or use "Batch paste".
        </p>
      )}
    </div>
  );
}
