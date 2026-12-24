export interface DocumentInfo {
  doc_id: string;
  filename: string;
  chunk_count: number;
}

export interface Citation {
  index: number;
  doc_id: string;
  filename: string;
  page: number;
  section: string;
  snippet: string;
  score: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  steps?: string[];
  rewritten_queries?: string[];
  grounded?: boolean;
}
