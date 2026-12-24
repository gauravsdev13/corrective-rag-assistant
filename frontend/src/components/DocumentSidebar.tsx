"use client";

import React, { useRef, useState } from "react";
import { FileText, Sparkles, Trash2, Upload, SlidersHorizontal } from "lucide-react";
import type { DocumentInfo } from "@/types/rag";

interface Props {
  apiUrl: string;
  documents: DocumentInfo[];
  useHybrid: boolean;
  useReranker: boolean;
  onToggleHybrid: (v: boolean) => void;
  onToggleReranker: (v: boolean) => void;
  onRefresh: () => Promise<void>;
}

export function DocumentSidebar({
  apiUrl,
  documents,
  useHybrid,
  useReranker,
  onToggleHybrid,
  onToggleReranker,
  onRefresh,
}: Props) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setStatus(`Indexing ${file.name}...`);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${apiUrl}/documents/upload`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setStatus(data.message);
      await onRefresh();
    } catch (err) {
      setStatus(err instanceof Error ? err.message : "Upload error");
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleLoadSample() {
    setBusy(true);
    setStatus("Loading sample architecture guide...");
    try {
      const res = await fetch(`${apiUrl}/documents/sample`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to load sample");
      setStatus(data.message);
      await onRefresh();
    } catch (err) {
      setStatus(err instanceof Error ? err.message : "Error loading sample");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(docId: string) {
    setBusy(true);
    try {
      await fetch(`${apiUrl}/documents/${docId}`, { method: "DELETE" });
      await onRefresh();
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="w-80 shrink-0 border-r border-slate-800 bg-slate-950/70 p-4 flex flex-col gap-5">
      <div>
        <h1 className="text-lg font-semibold text-white tracking-tight">
          Corrective RAG
        </h1>
        <p className="text-xs text-slate-400 mt-1">
          Gemini + Qdrant Hybrid + LangGraph
        </p>
      </div>

      <div className="flex flex-col gap-2">
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.md,.txt"
          onChange={handleUpload}
          className="hidden"
        />
        <button
          onClick={() => fileInputRef.current?.click()}
          disabled={busy}
          className="flex items-center justify-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-3 py-2 text-sm font-medium text-white transition cursor-pointer"
        >
          <Upload className="w-4 h-4" />
          Upload PDF / MD / TXT
        </button>

        <button
          onClick={handleLoadSample}
          disabled={busy}
          className="flex items-center justify-center gap-2 rounded-lg border border-slate-700 hover:border-slate-500 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5 text-amber-400" />
          Load Sample Architecture Doc
        </button>

        {status && (
          <p className="text-xs text-indigo-300 bg-indigo-950/50 border border-indigo-900/60 rounded-md px-2.5 py-1.5">
            {status}
          </p>
        )}
      </div>

      <div className="border-t border-slate-800 pt-4">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          <SlidersHorizontal className="w-3.5 h-3.5" />
          Retrieval Pipeline
        </div>
        <label className="flex items-center justify-between text-sm text-slate-300 mb-2 cursor-pointer">
          <span>Hybrid Search (Dense + BM25)</span>
          <input
            type="checkbox"
            checked={useHybrid}
            onChange={(e) => onToggleHybrid(e.target.checked)}
            className="accent-indigo-500"
          />
        </label>
        <label className="flex items-center justify-between text-sm text-slate-300 cursor-pointer">
          <span>Cross-Encoder / LLM Rerank</span>
          <input
            type="checkbox"
            checked={useReranker}
            onChange={(e) => onToggleReranker(e.target.checked)}
            className="accent-indigo-500"
          />
        </label>
      </div>

      <div className="border-t border-slate-800 pt-4 flex-1 overflow-y-auto">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
          Indexed Documents ({documents.length})
        </div>
        {documents.length === 0 ? (
          <p className="text-xs text-slate-500">
            No documents yet. Upload a file or load the sample doc to begin.
          </p>
        ) : (
          <ul className="space-y-2">
            {documents.map((doc) => (
              <li
                key={doc.doc_id}
                className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-2"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <FileText className="w-4 h-4 text-indigo-400 shrink-0" />
                  <div className="min-w-0">
                    <p className="text-xs font-medium text-slate-200 truncate">
                      {doc.filename}
                    </p>
                    <p className="text-[11px] text-slate-500">
                      {doc.chunk_count} chunks
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => handleDelete(doc.doc_id)}
                  title="Delete document"
                  className="text-slate-500 hover:text-rose-400 p-1 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </aside>
  );
}
