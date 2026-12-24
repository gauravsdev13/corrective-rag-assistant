"use client";

import React from "react";
import { BookOpen, X } from "lucide-react";
import type { Citation } from "@/types/rag";

interface Props {
  citation: Citation | null;
  onClose: () => void;
}

export function CitationDrawer({ citation, onClose }: Props) {
  if (!citation) return null;

  return (
    <aside className="w-80 shrink-0 border-l border-slate-800 bg-slate-950/80 p-4 flex flex-col gap-3">
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <BookOpen className="w-4 h-4 text-indigo-400" />
          Source [{citation.index}]
        </div>
        <button
          onClick={onClose}
          className="text-slate-400 hover:text-white cursor-pointer"
          aria-label="Close citation inspector"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="space-y-1.5 text-xs">
        <p className="text-slate-200 font-medium">{citation.filename}</p>
        <div className="flex flex-wrap gap-2 text-slate-400">
          <span className="rounded bg-slate-900 px-2 py-0.5 border border-slate-800">
            Page {citation.page}
          </span>
          <span className="rounded bg-slate-900 px-2 py-0.5 border border-slate-800">
            {citation.section}
          </span>
          <span className="rounded bg-indigo-950/60 text-indigo-300 px-2 py-0.5 border border-indigo-900/50">
            Score: {citation.score.toFixed(3)}
          </span>
        </div>
      </div>

      <div className="mt-2 rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-xs leading-relaxed text-slate-300 whitespace-pre-wrap overflow-y-auto">
        {citation.snippet}
      </div>
    </aside>
  );
}
