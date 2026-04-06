import React, { useState } from "react";
import {
  BookOpen,
  Search,
  Network,
  ChevronRight,
  ExternalLink,
  Layers,
} from "lucide-react";

/* ── demo data ───────────────────────────────────────────── */

const ONTOLOGY_SOURCES = [
  { name: "OncoTree", version: "2024.1", terms: 868, description: "MSK tumor type classification" },
  { name: "NCI Thesaurus", version: "24.10e", terms: 178432, description: "NCI comprehensive cancer ontology" },
  { name: "Orphanet", version: "2024-Q4", terms: 6142, description: "Rare disease classification" },
  { name: "SEER", version: "2024", terms: 12345, description: "Surveillance registry codes" },
  { name: "ICD-O-3", version: "2024", terms: 8500, description: "Morphology & topography codes" },
  { name: "SNOMED-CT", version: "2024-09", terms: 354000, description: "Clinical terminology" },
];

interface OntologyNode {
  id: string;
  label: string;
  source: string;
  code: string;
  children?: OntologyNode[];
  crossMappings?: { source: string; code: string; label: string }[];
}

const ONTOLOGY_TREE: OntologyNode[] = [
  {
    id: "adrenal",
    label: "Adrenal Gland Tumors",
    source: "OncoTree",
    code: "ADRENAL_GLAND",
    children: [
      {
        id: "acc",
        label: "Adrenocortical Carcinoma",
        source: "OncoTree",
        code: "ACC",
        crossMappings: [
          { source: "NCI", code: "C9325", label: "Adrenal Cortex Carcinoma" },
          { source: "Orphanet", code: "ORPHA:1501", label: "Adrenocortical carcinoma" },
          { source: "SEER", code: "8370/3", label: "Adrenal cortical carcinoma" },
          { source: "ICD-O-3", code: "8370/3", label: "Adrenal cortical carcinoma, NOS" },
          { source: "SNOMED-CT", code: "255029002", label: "Adrenocortical carcinoma" },
        ],
        children: [
          { id: "acc-wnt", label: "ACC, Wnt-activated", source: "Molecular", code: "ACC-WNT", crossMappings: [{ source: "TCGA", code: "ACC-C1A", label: "Cluster C1A (aggressive)" }] },
          { id: "acc-p53", label: "ACC, TP53-mutant", source: "Molecular", code: "ACC-TP53", crossMappings: [{ source: "TCGA", code: "ACC-C1A", label: "Cluster C1A (aggressive)" }] },
          { id: "acc-noise", label: "ACC, Steroid-high", source: "Molecular", code: "ACC-STER", crossMappings: [{ source: "TCGA", code: "ACC-C1B", label: "Cluster C1B (indolent)" }] },
        ],
      },
      {
        id: "aca",
        label: "Adrenocortical Adenoma",
        source: "OncoTree",
        code: "ACA",
        crossMappings: [
          { source: "NCI", code: "C4163", label: "Adrenal Cortex Adenoma" },
          { source: "ICD-O-3", code: "8370/0", label: "Adrenal cortical adenoma, NOS" },
        ],
      },
      {
        id: "pheo",
        label: "Pheochromocytoma",
        source: "OncoTree",
        code: "PHC",
        crossMappings: [
          { source: "NCI", code: "C3326", label: "Pheochromocytoma" },
          { source: "Orphanet", code: "ORPHA:29072", label: "Pheochromocytoma" },
        ],
      },
    ],
  },
];

const SEARCH_RESULTS = [
  { source: "OncoTree", code: "ACC", label: "Adrenocortical Carcinoma", parents: ["Adrenal Gland Tumors"] },
  { source: "NCI", code: "C9325", label: "Adrenal Cortex Carcinoma", parents: ["Adrenal Gland Neoplasms", "Endocrine Neoplasms"] },
  { source: "Orphanet", code: "ORPHA:1501", label: "Adrenocortical carcinoma", parents: ["Rare adrenal tumor", "Rare endocrine disease"] },
  { source: "SEER", code: "8370/3", label: "Adrenal cortical carcinoma", parents: ["Malignant epithelial neoplasms"] },
];

export default function OntologyBrowserPage() {
  const [search, setSearch] = useState("adrenocortical carcinoma");
  const [expanded, setExpanded] = useState<Set<string>>(new Set(["adrenal", "acc"]));
  const [selectedNode, setSelectedNode] = useState<string>("acc");

  const toggle = (id: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  };

  const renderTree = (nodes: OntologyNode[], depth = 0) => (
    <div className="space-y-0.5">
      {nodes.map((node) => (
        <div key={node.id}>
          <button
            onClick={() => { toggle(node.id); setSelectedNode(node.id); }}
            className={`w-full flex items-center gap-1.5 px-2 py-1.5 rounded text-xs text-left hover:bg-neutral-50 transition-colors ${selectedNode === node.id ? "bg-neutral-100 font-bold" : ""}`}
            style={{ paddingLeft: `${depth * 16 + 8}px` }}
          >
            {node.children ? (
              <ChevronRight className={`h-3 w-3 flex-shrink-0 transition-transform ${expanded.has(node.id) ? "rotate-90" : ""}`} />
            ) : (
              <div className="w-3" />
            )}
            <span className="text-neutral-900">{node.label}</span>
            <span className="text-[10px] text-neutral-400 ml-auto font-mono">{node.code}</span>
          </button>
          {node.children && expanded.has(node.id) && renderTree(node.children, depth + 1)}
        </div>
      ))}
    </div>
  );

  const findNode = (nodes: OntologyNode[], id: string): OntologyNode | null => {
    for (const n of nodes) {
      if (n.id === id) return n;
      if (n.children) {
        const found = findNode(n.children, id);
        if (found) return found;
      }
    }
    return null;
  };

  const selected = findNode(ONTOLOGY_TREE, selectedNode);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Ontology Browser</h1>
          <p className="text-sm text-neutral-500 mt-1">OncoTree, NCI Thesaurus, Orphanet, and SEER cross-mapping explorer</p>
        </div>
      </div>

      {/* ── sources ───────────────────────────────────── */}
      <div className="grid grid-cols-6 gap-2">
        {ONTOLOGY_SOURCES.map((s) => (
          <div key={s.name} className="p-2 rounded-lg border border-neutral-200 text-center">
            <p className="text-xs font-bold text-neutral-900">{s.name}</p>
            <p className="text-[10px] text-neutral-500">{s.terms.toLocaleString()} terms</p>
            <p className="text-[10px] text-neutral-400">{s.version}</p>
          </div>
        ))}
      </div>

      {/* ── search ────────────────────────────────────── */}
      <div className="relative">
        <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
        <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search ontology terms..." className="w-full pl-10 pr-3 py-2.5 rounded-lg border border-neutral-200 text-sm focus:outline-none focus:border-neutral-900" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── tree ─────────────────────────────────────── */}
        <div className="p-4 rounded-lg border border-neutral-200 max-h-[500px] overflow-auto">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Hierarchy</h3>
          {renderTree(ONTOLOGY_TREE)}
        </div>

        {/* ── detail ───────────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          {selected && (
            <>
              <div className="p-4 rounded-lg border border-neutral-200">
                <div className="flex items-center gap-2 mb-3">
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-900 text-white">{selected.source}</span>
                  <span className="font-mono text-xs text-neutral-500">{selected.code}</span>
                </div>
                <h3 className="text-lg font-bold text-neutral-900 mb-2">{selected.label}</h3>

                {selected.crossMappings && selected.crossMappings.length > 0 && (
                  <div>
                    <p className="text-xs font-semibold text-neutral-900 mb-2">Cross-Ontology Mappings</p>
                    <div className="overflow-auto">
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="border-b border-neutral-200 text-neutral-500">
                            <th className="text-left pb-2">Source</th>
                            <th className="text-left pb-2">Code</th>
                            <th className="text-left pb-2">Label</th>
                          </tr>
                        </thead>
                        <tbody>
                          {selected.crossMappings.map((m) => (
                            <tr key={`${m.source}-${m.code}`} className="border-b border-neutral-100">
                              <td className="py-2"><span className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] font-bold text-neutral-700">{m.source}</span></td>
                              <td className="py-2 font-mono text-[10px]">{m.code}</td>
                              <td className="py-2 text-neutral-700">{m.label}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>

              {/* ── search results ─────────────────────── */}
              {search && (
                <div className="p-4 rounded-lg border border-neutral-200">
                  <h3 className="text-xs font-semibold text-neutral-900 mb-2">Search Results for "{search}"</h3>
                  <div className="space-y-2">
                    {SEARCH_RESULTS.map((r) => (
                      <div key={`${r.source}-${r.code}`} className="flex items-center gap-3 p-2 rounded border border-neutral-100 hover:bg-neutral-50 cursor-pointer">
                        <span className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] font-bold text-neutral-700 flex-shrink-0">{r.source}</span>
                        <div className="flex-1">
                          <p className="text-xs font-medium text-neutral-900">{r.label}</p>
                          <p className="text-[10px] text-neutral-400">{r.parents.join(" > ")}</p>
                        </div>
                        <span className="font-mono text-[10px] text-neutral-500">{r.code}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
