// marc-api.x402layer.cc: forwards the MARC decision API's routes to Modal and nothing else.
// The visitor's address goes to Modal in x-marc-client-ip, trusted there only with x-marc-proxy-key.

interface Env {
  UPSTREAM: string;
  MARC_PROXY_KEY: string;
  /** hex of HMAC(SUPABASE_SERVICE_ROLE_KEY, "sgl.marc-direct.v1"): the key sgl-compute signs paid calls with (never the root secret). */
  MARC_DIRECT_KEY?: string;
  DECIDE_LIMIT: { limit(options: { key: string }): Promise<{ success: boolean }> };
}

const MAX_BODY = 200_000;
const ROUTES: Record<string, string[]> = {
  "/health": ["GET", "HEAD", "OPTIONS"],
  "/samples": ["GET", "HEAD", "OPTIONS"],
  "/benchmarks": ["GET", "HEAD", "OPTIONS"],
  "/decide": ["POST", "OPTIONS"],
};

// One visitor usually holds a whole IPv6 /64, so an IPv6 address is keyed by its /64: rotating the low bits
// would otherwise give a fresh rate-limit window per address.
function clientKey(ip: string): string {
  if (!ip.includes(":")) return ip;
  const [head, tail = ""] = ip.split("::");
  const left = head ? head.split(":") : [];
  const right = tail ? tail.split(":") : [];
  const groups = ip.includes("::") ? [...left, ...Array(8 - left.length - right.length).fill("0"), ...right] : left;
  return groups.slice(0, 4).map((g) => g.toLowerCase().replace(/^0+(?=.)/, "")).join(":") + "::/64";
}

const DIRECT_LABEL = "sgl.marc-direct.v1";
const DIRECT_WINDOW_S = 120;
const enc = new TextEncoder();
const toHex = (buf: ArrayBuffer) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
const fromHex = (h: string) => new Uint8Array((h.match(/../g) ?? []).map((x) => parseInt(x, 16)));

/** A paid call from sgl-compute (/compute/marc/decide): signed over the timestamp and the exact body. */
async function signedByCompute(request: Request, body: ArrayBuffer, keyHex: string | undefined): Promise<boolean> {
  const ts = request.headers.get("x-marc-direct-ts") ?? "";
  const sig = (request.headers.get("x-marc-direct-sig") ?? "").toLowerCase();
  if (!keyHex || !/^[0-9a-f]{64}$/.test(keyHex) || !/^\d{10}$/.test(ts) || !/^[0-9a-f]{64}$/.test(sig)) return false;
  if (Math.abs(Date.now() / 1000 - Number(ts)) > DIRECT_WINDOW_S) return false;
  const bodyHash = toHex(await crypto.subtle.digest("SHA-256", body));
  const key = await crypto.subtle.importKey("raw", fromHex(keyHex), { name: "HMAC", hash: "SHA-256" }, false, ["verify"]);
  return crypto.subtle.verify("HMAC", key, fromHex(sig), enc.encode(`${DIRECT_LABEL}\n${ts}\n${bodyHash}`));
}

function error(status: number, detail: string): Response {
  return new Response(JSON.stringify({ detail }), { status, headers: { "content-type": "application/json" } });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const allowed = ROUTES[url.pathname];
    if (!allowed) return error(404, "not found");
    if (!allowed.includes(request.method)) return error(405, "method not allowed");

    const ip = clientKey(request.headers.get("cf-connecting-ip") ?? "unknown");
    const headers = new Headers();
    for (const [name, value] of request.headers) {
      const n = name.toLowerCase();
      // Visitors cannot set the trusted headers, and Cloudflare's own headers stay at the edge.
      if (n.startsWith("x-marc-") || n.startsWith("cf-") || n === "host" || n === "x-forwarded-for") continue;
      headers.set(name, value);
    }
    const signedHeaders = request.headers.has("x-marc-direct-sig") || request.headers.has("x-marc-direct-ts");
    headers.set("x-marc-client-ip", ip);
    if (env.MARC_PROXY_KEY) headers.set("x-marc-proxy-key", env.MARC_PROXY_KEY);

    let body: ArrayBuffer | undefined;
    let paid = false;
    if (request.method === "POST") {
      if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY) return error(413, "request too large");
      body = await request.arrayBuffer();
      if (body.byteLength > MAX_BODY) return error(413, "request too large");
      if (signedHeaders) {
        // A paid call: priced and limited per payer by sgl-compute, so the demo's per-address limit does not apply.
        // Anything that claims to be signed and is not is refused, never downgraded to the free path.
        if (!(await signedByCompute(request, body, env.MARC_DIRECT_KEY))) return error(401, "bad signature");
        headers.set("x-marc-paid", "1");
        paid = true;
      } else {
        const { success } = await env.DECIDE_LIMIT.limit({ key: ip });
        if (!success) return error(429, "rate limit: too many decisions from this address");
      }
    }

    const started = Date.now();
    const upstream = await fetch(env.UPSTREAM + url.pathname, { method: request.method, headers, body });
    // Metering: one line per paid decision (Workers Logs), to set against the Modal bill.
    if (paid) console.log(JSON.stringify({ event: "marc_paid_decision", status: upstream.status, ms: Date.now() - started, bytes: body?.byteLength ?? 0 }));
    // Modal's CORS headers pass through unchanged, so the allowed origins live in one place (demo_modal.py).
    return new Response(upstream.body, { status: upstream.status, headers: upstream.headers });
  },
};
