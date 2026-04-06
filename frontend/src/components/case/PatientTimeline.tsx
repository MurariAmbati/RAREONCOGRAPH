import React from "react";
import {
  Pill,
  FlaskConical,
  Dna,
  Activity,
  FileText,
  Calendar,
  ArrowRight,
  Circle,
} from "lucide-react";

/* ── types ───────────────────────────────────────────────── */

interface TimelineEvent {
  id: string;
  date: string;
  type: "diagnosis" | "treatment" | "procedure" | "lab" | "imaging" | "molecular" | "response" | "progression" | "note";
  title: string;
  description?: string;
  details?: Record<string, string>;
}

/* ── demo data ───────────────────────────────────────────── */

const DEMO_EVENTS: TimelineEvent[] = [
  {
    id: "1",
    date: "2023-03-15",
    type: "diagnosis",
    title: "Initial Diagnosis — Adrenocortical Carcinoma",
    description: "Biopsy-confirmed ACC, left adrenal gland. Stage III (pT3N0M0).",
    details: { Histology: "Adrenocortical carcinoma, NOS", Grade: "High", "Weiss Score": "6/9" },
  },
  {
    id: "2",
    date: "2023-03-22",
    type: "molecular",
    title: "Molecular Profiling — Foundation Medicine",
    description: "Comprehensive genomic profiling via FoundationOne CDx.",
    details: { "Key Findings": "TP53 R273H, CTNNB1 S45F, MDM2 amp, CDKN2A del", TMB: "8.2 mut/Mb", MSI: "Stable" },
  },
  {
    id: "3",
    date: "2023-04-01",
    type: "procedure",
    title: "Left Adrenalectomy",
    description: "Radical adrenalectomy with regional lymph node dissection. R0 resection.",
    details: { Margins: "Negative", "Nodes Examined": "12", "Nodes Positive": "0" },
  },
  {
    id: "4",
    date: "2023-04-15",
    type: "treatment",
    title: "Mitotane Initiated",
    description: "Adjuvant mitotane therapy started. Target serum level 14-20 mg/L.",
    details: { Drug: "Mitotane", Dose: "2g/day titrated to 6g/day", Route: "Oral" },
  },
  {
    id: "5",
    date: "2023-07-20",
    type: "imaging",
    title: "CT Chest/Abdomen/Pelvis",
    description: "Surveillance imaging at 3 months post-surgery.",
    details: { Finding: "No evidence of recurrence", "Mitotane Level": "16.2 mg/L" },
  },
  {
    id: "6",
    date: "2023-10-25",
    type: "response",
    title: "Clinical Response — Stable",
    description: "6-month assessment: No measurable disease. Mitotane level therapeutic.",
  },
  {
    id: "7",
    date: "2024-01-10",
    type: "progression",
    title: "Disease Progression Detected",
    description: "CT shows new hepatic lesions (2) and pulmonary nodule (1). Rising cortisol.",
    details: { "Liver Lesions": "2 (1.5cm, 0.8cm)", "Lung Nodule": "0.6cm RLL", Cortisol: "28 μg/dL" },
  },
  {
    id: "8",
    date: "2024-01-25",
    type: "treatment",
    title: "EDP + Mitotane Initiated",
    description: "Etoposide/Doxorubicin/Cisplatin plus continued mitotane.",
    details: { Regimen: "EDP-M", Cycles: "Planned 6", "Cycle 1 Date": "2024-01-25" },
  },
  {
    id: "9",
    date: "2024-03-15",
    type: "lab",
    title: "Post-C2 Labs & Assessment",
    description: "After 2 cycles EDP-M. Mixed response.",
    details: { "Liver Lesion 1": "1.2cm (↓)", "Liver Lesion 2": "0.9cm (↑)", Cortisol: "22 μg/dL (↓)" },
  },
  {
    id: "10",
    date: "2024-04-01",
    type: "note",
    title: "Tumor Board Discussion",
    description: "Recommended transfer learning analysis via RareOncoGraph. Consider MDM2 inhibitor trial given amplification and insufficient response to EDP-M.",
  },
  {
    id: "11",
    date: "2024-04-05",
    type: "molecular",
    title: "RareOncoGraph Analysis Completed",
    description: "Transfer analysis identified HCC, PHEO, and STS as disease analogs. MDM2 inhibitor trial recommended (NCT04979902).",
    details: { "Top Analog": "HCC (78% similarity)", "Key Target": "MDM2 amplification", "Trial Match": "NCT04979902" },
  },
];

/* ── icon & color for event type ─────────────────────────── */

const typeConfig: Record<TimelineEvent["type"], { icon: React.ElementType; bg: string }> = {
  diagnosis: { icon: FileText, bg: "bg-neutral-900" },
  treatment: { icon: Pill, bg: "bg-neutral-700" },
  procedure: { icon: FlaskConical, bg: "bg-neutral-800" },
  lab: { icon: Activity, bg: "bg-neutral-500" },
  imaging: { icon: Circle, bg: "bg-neutral-400" },
  molecular: { icon: Dna, bg: "bg-neutral-900" },
  response: { icon: ArrowRight, bg: "bg-neutral-600" },
  progression: { icon: Activity, bg: "bg-neutral-900" },
  note: { icon: Calendar, bg: "bg-neutral-300" },
};

/* ── component ───────────────────────────────────────────── */

export default function PatientTimeline({ events = DEMO_EVENTS }: { events?: TimelineEvent[] }) {
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-lg font-bold text-neutral-900">Patient Timeline</h3>
          <p className="text-xs text-neutral-500">{events.length} events &middot; {events[0]?.date} — {events[events.length - 1]?.date}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          {(Object.keys(typeConfig) as TimelineEvent["type"][]).map((t) => (
            <span key={t} className="flex items-center gap-1 text-[10px] text-neutral-500 capitalize">
              <span className={`h-2 w-2 rounded-full ${typeConfig[t].bg}`} />
              {t}
            </span>
          ))}
        </div>
      </div>

      {/* ── timeline ───────────────────────────────────── */}
      <div className="relative">
        {/* vertical line */}
        <div className="absolute left-5 top-0 bottom-0 w-px bg-neutral-200" />

        <div className="space-y-0">
          {events.map((event, idx) => {
            const config = typeConfig[event.type];
            const Icon = config.icon;
            return (
              <div key={event.id} className="relative flex gap-4 pb-6">
                {/* dot */}
                <div className={`relative z-10 flex h-10 w-10 items-center justify-center rounded-full ${config.bg} flex-shrink-0`}>
                  <Icon className="h-4 w-4 text-white" />
                </div>

                {/* content */}
                <div className="flex-1 pt-1">
                  <div className="flex items-start justify-between">
                    <div>
                      <p className="text-sm font-semibold text-neutral-900">{event.title}</p>
                      {event.description && (
                        <p className="text-xs text-neutral-600 mt-0.5">{event.description}</p>
                      )}
                    </div>
                    <time className="text-xs text-neutral-400 flex-shrink-0 ml-4">
                      {new Date(event.date).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })}
                    </time>
                  </div>

                  {/* detail badges */}
                  {event.details && (
                    <div className="flex flex-wrap gap-2 mt-2">
                      {Object.entries(event.details).map(([k, v]) => (
                        <span key={k} className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-neutral-200 text-[10px]">
                          <span className="text-neutral-500">{k}:</span>
                          <span className="font-medium text-neutral-900">{v}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
