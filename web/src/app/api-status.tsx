import { fetchHealth } from "../lib/api";

/** Server Component — uses API_URL binding on Vercel when available. */
export default async function ApiStatus() {
  try {
    const health = await fetchHealth();
    return (
      <span className="hidden items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-[var(--mist)] sm:inline-flex">
        <span className="h-2 w-2 rounded-full bg-[var(--accent)]" />
        API {health.version} · {health.modelPresent ? "model ready" : "model missing"}
      </span>
    );
  } catch {
    return (
      <span className="hidden items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-[var(--mist)] sm:inline-flex">
        <span className="h-2 w-2 rounded-full bg-[var(--warn)]" />
        API unreachable locally — start with vercel dev
      </span>
    );
  }
}
