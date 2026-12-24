"use client";

import React, { useState } from "react";
import { CheckCircle2, Loader2, Send, ShieldAlert, Workflow } from "lucide-react";
import type { ChatMessage, Citation } from "@/types/rag";

interface Props {
  apiUrl: string;
  useHybrid: boolean;
  useReranker: boolean;
  onSelectCitation: (c: Citation) => void;
}

export function ChatPanel({
  apiUrl,
  useHybrid,
  useReranker,
  onSelectCitation,
}: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [liveSteps, setLiveSteps] = useState<string[]>([]);

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    setLiveSteps([]);

    try {
      const res = await fetch(`${apiUrl}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          use_hybrid: useHybrid,
          use_reranker: useReranker,
        }),
      });

      if (!res.ok || !res.body) {
        throw new Error(`Request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const rawEvent of parts) {
          const line = rawEvent.trim();
          if (!line.startsWith("data:")) continue;
          const payload = JSON.parse(line.slice(5).trim());

          if (payload.type === "step" && payload.message) {
            setLiveSteps((prev) => [...prev, payload.message]);
          } else if (payload.type === "result") {
            const data = payload.data;
            const assistantMsg: ChatMessage = {
              id: crypto.randomUUID(),
              role: "assistant",
              content: data.answer,
              citations: data.citations,
              steps: data.steps,
              rewritten_queries: data.rewritten_queries,
              grounded: data.grounded,
            };
            setMessages((prev) => [...prev, assistantMsg]);
          }
        }
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content:
            err instanceof Error
              ? `Error: ${err.message}`
              : "Failed to reach backend API.",
          grounded: false,
        },
      ]);
    } finally {
      setLoading(false);
      setLiveSteps([]);
    }
  }

  return (
    <main className="flex-1 flex flex-col min-w-0 h-screen">
      <div className="flex-1 overflow-y-auto p-6 space-y-6">
        {messages.length === 0 && (
          <div className="max-w-xl mx-auto mt-20 text-center space-y-3">
            <h2 className="text-2xl font-semibold text-white">
              Ask Your Knowledge Base
            </h2>
            <p className="text-sm text-slate-400">
              Every query runs through Hybrid Search (Qdrant + BM25), Reranking,
              and a LangGraph self-grading loop with inline citations.
            </p>
            <div className="flex flex-wrap justify-center gap-2 pt-2">
              {[
                "What formula is used for Reciprocal Rank Fusion?",
                "What happens if zero chunks pass the relevance grader?",
              ].map((sample) => (
                <button
                  key={sample}
                  onClick={() => setInput(sample)}
                  className="text-xs rounded-full border border-slate-700 bg-slate-900 hover:border-indigo-500 px-3 py-1.5 text-slate-300 transition cursor-pointer"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`max-w-3xl mx-auto flex flex-col gap-2 ${
              msg.role === "user" ? "items-end" : "items-start"
            }`}
          >
            <div
              className={`rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                msg.role === "user"
                  ? "bg-indigo-600 text-white max-w-xl"
                  : "bg-slate-900 border border-slate-800 text-slate-200 w-full"
              }`}
            >
              {msg.role === "assistant" && (
                <div className="flex items-center gap-2 mb-2 text-xs">
                  {msg.grounded ? (
                    <span className="inline-flex items-center gap-1 text-emerald-400">
                      <CheckCircle2 className="w-3.5 h-3.5" /> Grounded Answer
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-amber-400">
                      <ShieldAlert className="w-3.5 h-3.5" /> Unverified / Fallback
                    </span>
                  )}
                </div>
              )}

              <div>{msg.content}</div>

              {msg.citations && msg.citations.length > 0 && (
                <div className="mt-3 pt-3 border-t border-slate-800 flex flex-wrap gap-2">
                  {msg.citations.map((cit) => (
                    <button
                      key={cit.index}
                      onClick={() => onSelectCitation(cit)}
                      className="text-xs rounded-md bg-indigo-950/70 hover:bg-indigo-900 border border-indigo-800/70 text-indigo-200 px-2.5 py-1 transition cursor-pointer"
                    >
                      [{cit.index}] {cit.filename} (p.{cit.page})
                    </button>
                  ))}
                </div>
              )}

              {msg.steps && msg.steps.length > 0 && (
                <details className="mt-3 text-xs text-slate-400">
                  <summary className="cursor-pointer hover:text-slate-200 inline-flex items-center gap-1">
                    <Workflow className="w-3.5 h-3.5" />
                    Agent Trace ({msg.steps.length} steps)
                  </summary>
                  <ul className="mt-2 space-y-1 pl-4 list-disc">
                    {msg.steps.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="max-w-3xl mx-auto rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2">
            <div className="flex items-center gap-2 text-xs font-medium text-indigo-300">
              <Loader2 className="w-4 h-4 animate-spin" />
              Running Corrective RAG Pipeline...
            </div>
            <ul className="space-y-1 text-xs text-slate-400 pl-6 list-disc">
              {liveSteps.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <form
        onSubmit={handleSend}
        className="border-t border-slate-800 bg-slate-950/80 p-4"
      >
        <div className="max-w-3xl mx-auto flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about your uploaded documents..."
            className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-4 py-2.5 text-sm font-medium text-white inline-flex items-center gap-1.5 transition cursor-pointer"
          >
            <Send className="w-4 h-4" />
            Send
          </button>
        </div>
      </form>
    </main>
  );
}
