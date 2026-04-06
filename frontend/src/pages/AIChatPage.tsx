import React, { useState, useRef, useEffect } from "react";
import {
  Bot,
  Send,
  User,
  Sparkles,
  BookOpen,
  Shield,
  AlertTriangle,
  Copy,
  ThumbsUp,
  ThumbsDown,
  FileText,
  RotateCcw,
} from "lucide-react";

/* ── types ────────────────────────────────────────────────── */

interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: Date;
  citations?: { title: string; source: string; snippet: string }[];
  guardrail?: string;
  confidence?: number;
}

/* ── demo messages ────────────────────────────────────────── */

const DEMO_MESSAGES: ChatMessage[] = [
  {
    id: "sys-1",
    role: "system",
    content: "RareOncoGraph AI is a clinical decision-support LLM with RAG over NCCN, CIViC, OncoKB, and PubMed. All responses include evidence citations and clinical guardrails. This is NOT a substitute for physician judgment.",
    timestamp: new Date("2025-01-15T09:00:00"),
  },
  {
    id: "u-1",
    role: "user",
    content: "What are the evidence-based treatment options for adrenocortical carcinoma with TP53 R273H and CTNNB1 S45F mutations?",
    timestamp: new Date("2025-01-15T09:01:00"),
  },
  {
    id: "a-1",
    role: "assistant",
    content: `Based on the molecular profile (TP53 R273H GOF + CTNNB1 S45F activating), here are evidence-ranked treatment options:

**First-line (ENSAT Stage III-IV):**
1. **EDP-Mitotane** (Etoposide + Doxorubicin + Cisplatin + Mitotane) — FIRM-ACT trial demonstrated superior response rate vs. Streptozotocin-Mitotane (23.2% vs. 9.2%, p<0.001). [Tier I]

2. **Mitotane monotherapy** — For adjuvant setting (Weiss ≥3, Ki67 >10%). Target serum level 14-20 mg/L. [Tier I]

**Molecular-guided options:**
3. **MDM2 inhibitor (milademetan)** — TP53 R273H is a GOF mutation that may paradoxically respond to MDM2 inhibition via neomorphic GOF dependency. Active trial NCT04979902. [Tier II — Transfer from STS]

4. **Wnt pathway inhibitor** — CTNNB1 S45F activates canonical Wnt signaling. Preclinical efficacy with porcupine inhibitors (WNT974). NCT05432518 enrolling. [Tier III]

5. **Checkpoint immunotherapy** — Low TMB (4.2 mut/Mb) and immune-excluded phenotype predict poor single-agent response. Consider combination with anti-VEGF per RARE-IO trial. [Tier II-III]

**Not recommended:**
- PARP inhibitors (no HRD signature detected)
- MEK inhibitors (no RAS/RAF pathway activation)`,
    timestamp: new Date("2025-01-15T09:01:30"),
    citations: [
      { title: "Fassnacht M et al. FIRM-ACT Trial", source: "NEJM 2012;366:2189-97", snippet: "EDP-M vs. Sz-M in advanced ACC" },
      { title: "NCCN Guidelines v1.2025 Adrenal Gland Tumors", source: "NCCN", snippet: "ACC-3 treatment algorithm" },
      { title: "Subbiah V et al. Milademetan Phase II", source: "NCT04979902", snippet: "MDM2-amplified solid tumors" },
      { title: "CIViC EID:7845", source: "CIViC", snippet: "TP53 R273H - GOF - predictive" },
    ],
    confidence: 0.89,
    guardrail: "All recommendations require multidisciplinary tumor board review. Drug dosing not provided — refer to approved prescribing information.",
  },
  {
    id: "u-2",
    role: "user",
    content: "Is there any role for immunotherapy in this case given the cold immune microenvironment?",
    timestamp: new Date("2025-01-15T09:03:00"),
  },
  {
    id: "a-2",
    role: "assistant",
    content: `Given the immune-excluded ("cold") phenotype characterized by:
- Low CD8+ TIL density (8%)
- High M2 macrophage infiltration (15%)
- Low T-cell inflamed GEP (P22)
- CD8/Treg ratio 0.89 (unfavorable)

**Single-agent checkpoint inhibitors are unlikely to be effective.** The JAVELIN trial (avelumab in ACC) showed ORR of only 6%, with responses limited to patients with hot TME.

**Strategies to convert cold → hot:**

1. **Anti-PD-1 + anti-VEGF (Lenvatinib + Pembrolizumab)** — VEGF blockade can reprogram immunosuppressive TME. Precedent from endometrial cancer (KEYNOTE-775). RARE-IO trial enrolling ACC cohort. [Tier II]

2. **Anti-PD-1 + anti-CTLA-4 (Nivolumab + Ipilimumab)** — CTLA-4 blockade can expand T-cell repertoire. Case reports of response in ACC. [Tier III]

3. **Oncolytic virus (T-VEC or equivalent) + anti-PD-1** — Intratumoral injection to generate in situ vaccination effect. No ACC-specific data but biological rationale exists. [Tier IV]

The TGF-β signature score (P82) suggests TGF-β pathway may be a key immune exclusion driver — bintrafusp alfa (anti-PD-L1/TGF-β trap) could be relevant if available on compassionate use.`,
    timestamp: new Date("2025-01-15T09:03:45"),
    citations: [
      { title: "Le Tourneau C et al. JAVELIN Adrenal 100", source: "Lancet Oncol 2022;23:1–10", snippet: "Avelumab in advanced ACC ORR 6%" },
      { title: "Makker V et al. KEYNOTE-775", source: "NEJM 2022;386:437-48", snippet: "Lenvatinib + Pembrolizumab in EC" },
    ],
    confidence: 0.82,
    guardrail: "Immunotherapy recommendations for ACC are largely extrapolated from other tumor types. Discuss in tumor board and consider clinical trial enrollment.",
  },
];

const SUGGESTED_QUESTIONS = [
  "What is the expected prognosis with EDP-Mitotane for stage III ACC?",
  "Are there any CDK4/6 inhibitor trials for CDKN2A-methylated ACC?",
  "Explain the molecular rationale for Wnt inhibition in CTNNB1 S45F",
  "What monitoring schedule is recommended for mitotane serum levels?",
  "Summarize the evidence for MDM2 inhibitors in TP53-mutant cancers",
];

export default function AIChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>(DEMO_MESSAGES);
  const [input, setInput] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSend = () => {
    if (!input.trim()) return;
    const userMsg: ChatMessage = {
      id: `u-${messages.length}`,
      role: "user",
      content: input.trim(),
      timestamp: new Date(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setIsTyping(true);

    // simulate AI response
    setTimeout(() => {
      const aiMsg: ChatMessage = {
        id: `a-${messages.length}`,
        role: "assistant",
        content: "I'm processing your query against NCCN guidelines, CIViC, OncoKB, and PubMed. In a production deployment, this would return a RAG-augmented response with evidence citations and clinical guardrails. Please consult your tumor board for clinical decisions.",
        timestamp: new Date(),
        confidence: 0.75,
        guardrail: "Demo mode — no real LLM inference performed.",
      };
      setMessages((prev) => [...prev, aiMsg]);
      setIsTyping(false);
    }, 1500);
  };

  return (
    <div className="flex h-[calc(100vh-8rem)] gap-4">
      {/* ── chat area ─────────────────────────────────── */}
      <div className="flex-1 flex flex-col rounded-lg border border-neutral-200 overflow-hidden">
        {/* header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-neutral-200 bg-neutral-50">
          <div className="flex items-center gap-2">
            <Bot className="h-5 w-5 text-neutral-900" />
            <span className="text-sm font-bold text-neutral-900">RareOncoGraph AI</span>
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-900 text-white">RAG + Guardrails</span>
          </div>
          <div className="flex items-center gap-2 text-[10px] text-neutral-500">
            <Shield className="h-3 w-3" /> HIPAA Compliant
          </div>
        </div>

        {/* messages */}
        <div className="flex-1 overflow-auto p-4 space-y-4">
          {messages.map((msg) => (
            <div key={msg.id} className={`flex gap-3 ${msg.role === "user" ? "justify-end" : ""}`}>
              {msg.role !== "user" && (
                <div className={`w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 ${msg.role === "assistant" ? "bg-neutral-900 text-white" : "bg-neutral-200 text-neutral-600"}`}>
                  {msg.role === "assistant" ? <Bot className="h-4 w-4" /> : <Shield className="h-4 w-4" />}
                </div>
              )}
              <div className={`max-w-[75%] ${msg.role === "user" ? "bg-neutral-900 text-white rounded-2xl rounded-tr-sm px-4 py-3" : msg.role === "system" ? "bg-neutral-100 rounded-lg px-4 py-3 border border-neutral-200" : "bg-white rounded-2xl rounded-tl-sm px-4 py-3 border border-neutral-200"}`}>
                <div className={`text-xs whitespace-pre-wrap ${msg.role === "user" ? "text-white" : "text-neutral-800"}`}>{msg.content}</div>

                {/* citations */}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 pt-2 border-t border-neutral-200 space-y-1">
                    <p className="text-[10px] font-semibold text-neutral-500">Sources:</p>
                    {msg.citations.map((c, i) => (
                      <div key={i} className="flex items-start gap-1.5 text-[10px] text-neutral-600">
                        <BookOpen className="h-3 w-3 flex-shrink-0 mt-0.5" />
                        <span><strong>{c.title}</strong> — {c.source}</span>
                      </div>
                    ))}
                  </div>
                )}

                {/* guardrail */}
                {msg.guardrail && (
                  <div className="mt-2 flex items-start gap-1.5 p-2 rounded bg-neutral-50 border border-neutral-200">
                    <AlertTriangle className="h-3 w-3 text-neutral-500 flex-shrink-0 mt-0.5" />
                    <span className="text-[10px] text-neutral-500">{msg.guardrail}</span>
                  </div>
                )}

                {/* action buttons for assistant */}
                {msg.role === "assistant" && (
                  <div className="mt-2 flex items-center gap-2">
                    {msg.confidence !== undefined && (
                      <span className="text-[10px] text-neutral-400">Confidence: {(msg.confidence * 100).toFixed(0)}%</span>
                    )}
                    <div className="flex-1" />
                    <button className="p-1 rounded hover:bg-neutral-100"><Copy className="h-3 w-3 text-neutral-400" /></button>
                    <button className="p-1 rounded hover:bg-neutral-100"><ThumbsUp className="h-3 w-3 text-neutral-400" /></button>
                    <button className="p-1 rounded hover:bg-neutral-100"><ThumbsDown className="h-3 w-3 text-neutral-400" /></button>
                    <button className="p-1 rounded hover:bg-neutral-100"><RotateCcw className="h-3 w-3 text-neutral-400" /></button>
                  </div>
                )}
              </div>
              {msg.role === "user" && (
                <div className="w-7 h-7 rounded-full bg-neutral-200 flex items-center justify-center flex-shrink-0">
                  <User className="h-4 w-4 text-neutral-600" />
                </div>
              )}
            </div>
          ))}

          {isTyping && (
            <div className="flex gap-3">
              <div className="w-7 h-7 rounded-full bg-neutral-900 text-white flex items-center justify-center flex-shrink-0">
                <Bot className="h-4 w-4" />
              </div>
              <div className="bg-white rounded-2xl rounded-tl-sm px-4 py-3 border border-neutral-200">
                <div className="flex gap-1">
                  <div className="w-2 h-2 rounded-full bg-neutral-400 animate-bounce" style={{ animationDelay: "0ms" }} />
                  <div className="w-2 h-2 rounded-full bg-neutral-400 animate-bounce" style={{ animationDelay: "150ms" }} />
                  <div className="w-2 h-2 rounded-full bg-neutral-400 animate-bounce" style={{ animationDelay: "300ms" }} />
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* input */}
        <div className="p-4 border-t border-neutral-200">
          <div className="flex gap-2">
            <input value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()} placeholder="Ask about treatment options, molecular biology, clinical trials..." className="flex-1 px-4 py-2.5 rounded-lg border border-neutral-200 text-sm focus:outline-none focus:border-neutral-900" />
            <button onClick={handleSend} disabled={!input.trim()} className="px-4 py-2.5 rounded-lg bg-neutral-900 text-white hover:bg-neutral-800 transition-colors disabled:opacity-40">
              <Send className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* ── right panel ───────────────────────────────── */}
      <div className="w-64 space-y-4 flex-shrink-0">
        <div className="p-3 rounded-lg border border-neutral-200">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Suggested Questions</h3>
          <div className="space-y-1">
            {SUGGESTED_QUESTIONS.map((q) => (
              <button key={q} onClick={() => setInput(q)} className="w-full text-left p-2 rounded text-[10px] text-neutral-700 hover:bg-neutral-50 transition-colors">{q}</button>
            ))}
          </div>
        </div>

        <div className="p-3 rounded-lg border border-neutral-200">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Knowledge Sources</h3>
          <div className="space-y-1 text-[10px] text-neutral-600">
            {[
              { source: "NCCN Guidelines v1.2025", docs: "1,247" },
              { source: "CIViC Evidence", docs: "8,432" },
              { source: "OncoKB Annotations", docs: "6,891" },
              { source: "PubMed (indexed)", docs: "24.5M" },
              { source: "ClinicalTrials.gov", docs: "487K" },
              { source: "Local Case Database", docs: "342" },
            ].map((s) => (
              <div key={s.source} className="flex items-center justify-between">
                <span>{s.source}</span>
                <span className="text-neutral-400">{s.docs}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="p-3 rounded-lg border border-neutral-200">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Session Context</h3>
          <div className="space-y-1 text-[10px] text-neutral-600">
            <p><strong>Case:</strong> ACC-2024-0847</p>
            <p><strong>Patient:</strong> 52F, Stage III ACC</p>
            <p><strong>Key mutations:</strong> TP53 R273H, CTNNB1 S45F</p>
            <p><strong>Treatment line:</strong> 2nd (post EDP-M)</p>
            <p><strong>ECOG:</strong> 1</p>
          </div>
        </div>
      </div>
    </div>
  );
}
