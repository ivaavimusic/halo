// marc-api.x402layer.cc: forwards the MARC decision API's routes to Modal and nothing else.
// The visitor's address goes to Modal in x-marc-client-ip, trusted there only with x-marc-proxy-key.

interface Env {
  UPSTREAM: string;
  MARC_PROXY_KEY: string;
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
      } else {
        const { success } = await env.DECIDE_LIMIT.limit({ key: ip });
        if (!success) return error(429, "rate limit: too many decisions from this address");
      }
    }

    const started = Date.now();
    const upstream = await fetch(env.UPSTREAM + url.pathname, { method: request.method, headers, body });
    // Metering: one line per internal decision (Workers Logs), to set against the Modal bill.
    if (paid) console.log(JSON.stringify({ event: "marc_internal_decision", status: upstream.status, ms: Date.now() - started, bytes: body?.byteLength ?? 0 }));
    // Modal's CORS headers pass through unchanged, so the allowed origins live in one place (demo_modal.py).
    return new Response(upstream.body, { status: upstream.status, headers: upstream.headers });
  },
};
