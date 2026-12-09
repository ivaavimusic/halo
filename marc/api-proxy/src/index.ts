// marc-api.x402layer.cc: forwards the MARC decision API's routes to Modal and nothing else.
// The visitor's address goes to Modal in x-marc-client-ip, trusted there only with x-marc-proxy-key.

interface Env {
  UPSTREAM: string;
  MARC_PROXY_KEY: string;
  /** hex of HMAC(SUPABASE_SERVICE_ROLE_KEY, "sgl.marc-direct.v1"): the key sgl-compute signs paid calls with (never the root secret). */
  MARC_DIRECT_KEY?: string;
  /** One use per nonce per 60 s: a replayed signed call is refused (the signature window is shorter than 60 s). */
  /** Our own server-side callers (Studio planner): skips the public demo limit, has its own ceiling. */
  MARC_INTERNAL_KEY?: string;
  INTERNAL_LIMIT: { limit(options: { key: string }): Promise<{ success: boolean }> };
  NONCE_LIMIT: { limit(options: { key: string }): Promise<{ success: boolean }> };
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

const DIRECT_LABEL = "sgl.marc-direct.v2";
const DIRECT_WINDOW_S = 30;
const DIRECT_FUTURE_SKEW_S = 5;
const enc = new TextEncoder();
const toHex = (buf: ArrayBuffer) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
const fromHex = (h: string) => new Uint8Array((h.match(/../g) ?? []).map((x) => parseInt(x, 16)));

/** A paid call from sgl-compute (/compute/marc/decide): signed over the timestamp and the exact body. */
async function signedByCompute(request: Request, path: string, body: ArrayBuffer, env: Env): Promise<boolean> {
  const keyHex = env.MARC_DIRECT_KEY;
  const nonce = request.headers.get("x-marc-direct-nonce") ?? "";
  const ts = request.headers.get("x-marc-direct-ts") ?? "";
  const sig = (request.headers.get("x-marc-direct-sig") ?? "").toLowerCase();
  if (!keyHex || !/^[0-9a-f]{64}$/.test(keyHex) || !/^\d{10}$/.test(ts) || !/^[0-9a-f]{32}$/.test(nonce) || !/^[0-9a-f]{64}$/.test(sig)) return false;
  const age = Date.now() / 1000 - Number(ts);
  if (age > DIRECT_WINDOW_S || age < -DIRECT_FUTURE_SKEW_S) return false;
  const bodyHash = toHex(await crypto.subtle.digest("SHA-256", body));
  const key = await crypto.subtle.importKey("raw", fromHex(keyHex), { name: "HMAC", hash: "SHA-256" }, false, ["verify"]);
  const ok = await crypto.subtle.verify("HMAC", key, fromHex(sig), enc.encode(`${DIRECT_LABEL}\n${request.method}\n${path}\n${ts}\n${nonce}\n${bodyHash}`));
  if (!ok) return false;
  // Only a correctly signed nonce is spent, so garbage can not burn real ones.
  return (await env.NONCE_LIMIT.limit({ key: nonce })).success;
}

function sameSecret(sent: string, want: string | undefined): boolean {
  if (!want || want.length < 32 || sent.length !== want.length) return false;
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff |= sent.charCodeAt(i) ^ want.charCodeAt(i);
  return diff === 0;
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
    const internalSent = request.headers.get("x-marc-internal-key");
    const signedHeaders = request.headers.has("x-marc-direct-sig") || request.headers.has("x-marc-direct-ts") || request.headers.has("x-marc-direct-nonce");
    headers.set("x-marc-client-ip", ip);
    if (env.MARC_PROXY_KEY) headers.set("x-marc-proxy-key", env.MARC_PROXY_KEY);

    let body: ArrayBuffer | undefined;
    let paid = false;
    if (request.method === "POST") {
      if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY) return error(413, "request too large");
      body = await request.arrayBuffer();
      if (body.byteLength > MAX_BODY) return error(413, "request too large");
      if (internalSent !== null) {
        // Our own server (the Studio planner). A wrong key is refused, never downgraded to the free path.
        if (!sameSecret(internalSent, env.MARC_INTERNAL_KEY)) return error(401, "bad internal key");
        const { success } = await env.INTERNAL_LIMIT.limit({ key: "internal" });
        if (!success) return error(429, "rate limit: internal ceiling reached");
        headers.set("x-marc-paid", "1");
        paid = true;
      } else if (signedHeaders) {
        // A paid call: priced and limited per payer by sgl-compute, so the demo's per-address limit does not apply.
        // Anything that claims to be signed and is not is refused, never downgraded to the free path.
        if (!(await signedByCompute(request, url.pathname, body, env))) return error(401, "bad signature");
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
