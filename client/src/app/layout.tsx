import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "@fontsource/instrument-serif/400.css";
import "@fontsource/instrument-serif/400-italic.css";
import "./globals.css";
import { Provider } from "@/lib/store";
export const metadata: Metadata = { title: "RAGOps – Your RAG pipeline, under control", description: "Build, evaluate, debug and secure RAG pipelines." };
const boot = `try{var t=localStorage.getItem('ragops-theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'light');document.documentElement.dataset.theme=t}catch(e){}`;
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en" suppressHydrationWarning className={`${GeistSans.variable} ${GeistMono.variable}`}><head><script dangerouslySetInnerHTML={{ __html: boot }} /></head>
    <body><Provider>{children}</Provider></body></html>);
}
