import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Corrective RAG Assistant",
  description: "Production Hybrid + Corrective RAG powered by Gemini, Qdrant, and LangGraph",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
