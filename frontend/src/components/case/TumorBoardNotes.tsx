import React, { useState } from "react";
import {
  MessageSquare,
  Plus,
  Clock,
  User,
  Tag,
  Pin,
  Trash2,
  Edit3,
  CheckCircle,
  AlertTriangle,
  X,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

/* ── types ───────────────────────────────────────────────── */

interface BoardNote {
  id: string;
  caseId: string;
  author: string;
  authorRole: string;
  createdAt: string;
  updatedAt?: string;
  content: string;
  category: "clinical" | "molecular" | "treatment" | "trial" | "action" | "general";
  pinned: boolean;
  resolved: boolean;
  priority: "high" | "normal" | "low";
  tags: string[];
}

/* ── demo data ───────────────────────────────────────────── */

const DEMO_NOTES: BoardNote[] = [
  {
    id: "n1",
    caseId: "ROG-2024-0847",
    author: "Dr. Sarah Chen",
    authorRole: "physician",
    createdAt: "2024-04-01T10:30:00Z",
    content:
      "Patient presents with progressive ACC after 2 cycles EDP-M. Liver lesion 1 shows partial response (1.5→1.2cm) but lesion 2 shows growth (0.8→0.9cm). Cortisol trending down from 28 to 22. Mixed response — consider molecular-guided therapy switch.",
    category: "clinical",
    pinned: true,
    resolved: false,
    priority: "high",
    tags: ["mixed-response", "cortisol-monitoring"],
  },
  {
    id: "n2",
    caseId: "ROG-2024-0847",
    author: "Dr. James Rivera",
    authorRole: "researcher",
    createdAt: "2024-04-01T11:15:00Z",
    content:
      "RareOncoGraph transfer analysis reveals MDM2 amplification as primary actionable target. HCC analog (78% similarity) data suggests MDM2 inhibitors show 32% ORR in MDM2-amplified tumors. Recommend enrollment in NCT04979902 (MDM2 inhibitor Phase II).",
    category: "molecular",
    pinned: true,
    resolved: false,
    priority: "high",
    tags: ["MDM2", "transfer-analysis", "trial-eligible"],
  },
  {
    id: "n3",
    caseId: "ROG-2024-0847",
    author: "Dr. Anna Kowalski",
    authorRole: "admin",
    createdAt: "2024-04-01T11:45:00Z",
    content:
      "Consensus: Discontinue EDP-M after C3 if no further response. Prioritize MDM2 inhibitor trial enrollment. Continue mitotane as backbone therapy. Backup option: pembrolizumab given borderline TMB.",
    category: "treatment",
    pinned: false,
    resolved: false,
    priority: "normal",
    tags: ["consensus", "treatment-plan"],
  },
  {
    id: "n4",
    caseId: "ROG-2024-0847",
    author: "Dr. Sarah Chen",
    authorRole: "physician",
    createdAt: "2024-04-02T09:00:00Z",
    content:
      "ACTION: Schedule patient for MDM2 inhibitor trial screening visit. Coordinate with trial coordinator for NCT04979902 eligibility confirmation. Need updated labs + ECOG assessment.",
    category: "action",
    pinned: false,
    resolved: false,
    priority: "high",
    tags: ["action-item", "trial-screening"],
  },
  {
    id: "n5",
    caseId: "ROG-2024-0847",
    author: "Dr. James Rivera",
    authorRole: "researcher",
    createdAt: "2024-04-02T14:30:00Z",
    content:
      "CTNNB1 S45F creates additional vulnerability via Wnt/β-catenin pathway. If MDM2 inhibitor trial not available, Wnt pathway inhibitor + immunotherapy trial (NCT05225584) is viable alternative per RareOncoGraph evidence analysis.",
    category: "trial",
    pinned: false,
    resolved: false,
    priority: "normal",
    tags: ["CTNNB1", "Wnt-pathway", "backup-option"],
  },
  {
    id: "n6",
    caseId: "ROG-2024-0847",
    author: "Dr. Sarah Chen",
    authorRole: "physician",
    createdAt: "2024-03-20T16:00:00Z",
    content: "Completed first cycle of EDP-M. Patient tolerated well. Mild nausea (Grade 1), no neutropenia. Mitotane level stable at 15.8 mg/L.",
    category: "treatment",
    pinned: false,
    resolved: true,
    priority: "low",
    tags: ["cycle-1", "tolerability"],
  },
];

const CATEGORIES = ["all", "clinical", "molecular", "treatment", "trial", "action", "general"] as const;

/* ── component ───────────────────────────────────────────── */

export default function TumorBoardNotes({ caseId }: { caseId?: string }) {
  const { user } = useAppStore();
  const [notes, setNotes] = useState<BoardNote[]>(DEMO_NOTES);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [showResolved, setShowResolved] = useState(false);
  const [composing, setComposing] = useState(false);
  const [newContent, setNewContent] = useState("");
  const [newCategory, setNewCategory] = useState<BoardNote["category"]>("general");
  const [newPriority, setNewPriority] = useState<BoardNote["priority"]>("normal");
  const [newTags, setNewTags] = useState("");

  const filtered = notes.filter((n) => {
    if (categoryFilter !== "all" && n.category !== categoryFilter) return false;
    if (!showResolved && n.resolved) return false;
    return true;
  });

  const pinned = filtered.filter((n) => n.pinned);
  const unpinned = filtered.filter((n) => !n.pinned);

  const handleAdd = () => {
    if (!newContent.trim()) return;
    const note: BoardNote = {
      id: `n${Date.now()}`,
      caseId: caseId ?? "ROG-2024-0847",
      author: user?.name ?? "Unknown",
      authorRole: user?.role ?? "physician",
      createdAt: new Date().toISOString(),
      content: newContent,
      category: newCategory,
      pinned: false,
      resolved: false,
      priority: newPriority,
      tags: newTags.split(",").map((t) => t.trim()).filter(Boolean),
    };
    setNotes([note, ...notes]);
    setComposing(false);
    setNewContent("");
    setNewTags("");
  };

  const togglePin = (id: string) =>
    setNotes(notes.map((n) => (n.id === id ? { ...n, pinned: !n.pinned } : n)));
  const toggleResolve = (id: string) =>
    setNotes(notes.map((n) => (n.id === id ? { ...n, resolved: !n.resolved } : n)));
  const deleteNote = (id: string) =>
    setNotes(notes.filter((n) => n.id !== id));

  const categoryBg = (cat: string) => {
    switch (cat) {
      case "clinical": return "bg-neutral-900 text-white";
      case "molecular": return "bg-neutral-700 text-white";
      case "treatment": return "bg-neutral-500 text-white";
      case "trial": return "bg-neutral-400 text-white";
      case "action": return "bg-neutral-800 text-white";
      default: return "bg-neutral-200 text-neutral-700";
    }
  };

  return (
    <div className="space-y-4">
      {/* ── header ─────────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-lg font-bold text-neutral-900">Tumor Board Notes</h3>
          <p className="text-xs text-neutral-500">{notes.length} notes &middot; {pinned.length} pinned</p>
        </div>
        <button
          onClick={() => setComposing(true)}
          className="flex items-center gap-2 rounded-lg bg-neutral-900 px-3 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors"
        >
          <Plus className="h-4 w-4" />
          Add Note
        </button>
      </div>

      {/* ── filters ────────────────────────────────────── */}
      <div className="flex items-center gap-2 flex-wrap">
        {CATEGORIES.map((cat) => (
          <button
            key={cat}
            onClick={() => setCategoryFilter(cat)}
            className={`px-3 py-1 rounded-full text-xs font-medium capitalize transition-colors ${
              categoryFilter === cat
                ? "bg-neutral-900 text-white"
                : "bg-neutral-100 text-neutral-600 hover:bg-neutral-200"
            }`}
          >
            {cat}
          </button>
        ))}
        <label className="flex items-center gap-1.5 ml-2 text-xs text-neutral-500 cursor-pointer">
          <input
            type="checkbox"
            checked={showResolved}
            onChange={() => setShowResolved(!showResolved)}
            className="h-3.5 w-3.5 rounded border-neutral-300"
          />
          Show resolved
        </label>
      </div>

      {/* ── compose ────────────────────────────────────── */}
      {composing && (
        <div className="border border-neutral-200 rounded-lg p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-sm font-semibold text-neutral-900">New Note</span>
            <button onClick={() => setComposing(false)} className="text-neutral-400 hover:text-neutral-700">
              <X className="h-4 w-4" />
            </button>
          </div>
          <textarea
            value={newContent}
            onChange={(e) => setNewContent(e.target.value)}
            rows={3}
            placeholder="Enter your tumor board note…"
            className="w-full rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none resize-none"
          />
          <div className="flex items-center gap-3">
            <select
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value as BoardNote["category"])}
              className="rounded-lg border border-neutral-200 px-2 py-1 text-xs text-neutral-700 bg-white focus:border-neutral-900 outline-none"
            >
              {CATEGORIES.filter((c) => c !== "all").map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <select
              value={newPriority}
              onChange={(e) => setNewPriority(e.target.value as BoardNote["priority"])}
              className="rounded-lg border border-neutral-200 px-2 py-1 text-xs text-neutral-700 bg-white focus:border-neutral-900 outline-none"
            >
              <option value="high">High</option>
              <option value="normal">Normal</option>
              <option value="low">Low</option>
            </select>
            <input
              type="text"
              value={newTags}
              onChange={(e) => setNewTags(e.target.value)}
              placeholder="Tags (comma-separated)"
              className="flex-1 rounded-lg border border-neutral-200 px-2 py-1 text-xs text-neutral-700 placeholder:text-neutral-400 focus:border-neutral-900 outline-none"
            />
          </div>
          <div className="flex justify-end">
            <button
              onClick={handleAdd}
              disabled={!newContent.trim()}
              className="rounded-lg bg-neutral-900 px-4 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 disabled:opacity-50 transition-colors"
            >
              Post Note
            </button>
          </div>
        </div>
      )}

      {/* ── pinned notes ───────────────────────────────── */}
      {pinned.length > 0 && (
        <div className="space-y-2">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400 flex items-center gap-1">
            <Pin className="h-3 w-3" /> Pinned
          </p>
          {pinned.map((note) => (
            <NoteCard key={note.id} note={note} categoryBg={categoryBg} onPin={togglePin} onResolve={toggleResolve} onDelete={deleteNote} />
          ))}
        </div>
      )}

      {/* ── other notes ────────────────────────────────── */}
      <div className="space-y-2">
        {unpinned.map((note) => (
          <NoteCard key={note.id} note={note} categoryBg={categoryBg} onPin={togglePin} onResolve={toggleResolve} onDelete={deleteNote} />
        ))}
      </div>

      {filtered.length === 0 && (
        <div className="py-12 text-center text-sm text-neutral-400">
          <MessageSquare className="h-8 w-8 mx-auto mb-2 text-neutral-300" />
          No notes match the current filters
        </div>
      )}
    </div>
  );
}

/* ── note card ───────────────────────────────────────────── */

function NoteCard({
  note,
  categoryBg,
  onPin,
  onResolve,
  onDelete,
}: {
  note: BoardNote;
  categoryBg: (cat: string) => string;
  onPin: (id: string) => void;
  onResolve: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  return (
    <div
      className={`border rounded-lg p-4 transition-colors ${
        note.resolved
          ? "border-neutral-100 bg-neutral-50 opacity-60"
          : note.priority === "high"
          ? "border-neutral-300 bg-white"
          : "border-neutral-200 bg-white"
      }`}
    >
      {/* header */}
      <div className="flex items-start justify-between mb-2">
        <div className="flex items-center gap-2">
          <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold capitalize ${categoryBg(note.category)}`}>
            {note.category}
          </span>
          {note.priority === "high" && (
            <AlertTriangle className="h-3.5 w-3.5 text-neutral-900" />
          )}
          {note.resolved && (
            <span className="flex items-center gap-0.5 text-[10px] text-neutral-400">
              <CheckCircle className="h-3 w-3" /> Resolved
            </span>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button onClick={() => onPin(note.id)} className="p-1 rounded hover:bg-neutral-100 transition-colors" title={note.pinned ? "Unpin" : "Pin"}>
            <Pin className={`h-3.5 w-3.5 ${note.pinned ? "text-neutral-900" : "text-neutral-300"}`} />
          </button>
          <button onClick={() => onResolve(note.id)} className="p-1 rounded hover:bg-neutral-100 transition-colors" title={note.resolved ? "Unresolve" : "Resolve"}>
            <CheckCircle className={`h-3.5 w-3.5 ${note.resolved ? "text-neutral-900" : "text-neutral-300"}`} />
          </button>
          <button onClick={() => onDelete(note.id)} className="p-1 rounded hover:bg-neutral-100 transition-colors" title="Delete">
            <Trash2 className="h-3.5 w-3.5 text-neutral-300 hover:text-neutral-700" />
          </button>
        </div>
      </div>

      {/* body */}
      <p className="text-sm text-neutral-800 leading-relaxed">{note.content}</p>

      {/* footer */}
      <div className="flex items-center justify-between mt-3 pt-2 border-t border-neutral-100">
        <div className="flex items-center gap-2 text-[10px] text-neutral-400">
          <User className="h-3 w-3" />
          <span className="font-medium text-neutral-600">{note.author}</span>
          <span className="capitalize">({note.authorRole})</span>
          <span>&middot;</span>
          <Clock className="h-3 w-3" />
          <span>{new Date(note.createdAt).toLocaleString()}</span>
        </div>
        {note.tags.length > 0 && (
          <div className="flex items-center gap-1">
            <Tag className="h-3 w-3 text-neutral-300" />
            {note.tags.map((t) => (
              <span key={t} className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] text-neutral-500">{t}</span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
