"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ChatPanel } from "@/components/ChatPanel";
import { CitationDrawer } from "@/components/CitationDrawer";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import type { Citation, DocumentInfo } from "@/types/rag";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function HomePage() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [useHybrid, setUseHybrid] = useState(true);
  const [useReranker, setUseReranker] = useState(true);
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);

  const fetchDocuments = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (res.ok) {
        setDocuments(await res.json());
      }
    } catch {
      // Backend may not be running yet during initial page load
    }
  }, []);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  return (
    <div className="flex h-screen overflow-hidden bg-[#0b0f17]">
      <DocumentSidebar
        apiUrl={API_URL}
        documents={documents}
        useHybrid={useHybrid}
        useReranker={useReranker}
        onToggleHybrid={setUseHybrid}
        onToggleReranker={setUseReranker}
        onRefresh={fetchDocuments}
      />
      <ChatPanel
        apiUrl={API_URL}
        useHybrid={useHybrid}
        useReranker={useReranker}
        onSelectCitation={setSelectedCitation}
      />
      <CitationDrawer
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </div>
  );
}
