/**
 * Client → public /api/* (top-level rewrite to the api service).
 * Server → process.env.API_URL (Vercel service binding; internal only).
 */

export type ApiHealth = {
  status: string;
  service: string;
  version: string;
  modelPresent: boolean;
};

export type ApiPrediction = {
  filename?: string;
  label: "Male" | "Female";
  confidence: number;
  maleScore: number;
  femaleScore: number;
};

export type ApiModelInfo = {
  version: string;
  framework: string;
  path: string;
  classes: string[];
  imageSize: number;
  bytes: number;
};

function publicApiBase(): string {
  if (typeof window !== "undefined") return "";
  // Server components / route handlers: prefer binding, fall back to same-origin public path
  return (process.env.API_URL || "").replace(/\/$/, "");
}

export async function fetchHealth(): Promise<ApiHealth> {
  const base = publicApiBase();
  const path = base ? `${base}/health` : "/api/health";
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchModelInfo(): Promise<ApiModelInfo> {
  const base = publicApiBase();
  const path = base ? `${base}/v1/model` : "/api/v1/model";
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw new Error(`Model info failed (${res.status})`);
  return res.json();
}

/** Browser upload → public FastAPI predict (server-side ONNX). */
export async function predictViaApi(file: File): Promise<ApiPrediction> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch("/api/v1/predict", { method: "POST", body });
  if (!res.ok) {
    let detail = `Predict failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}
