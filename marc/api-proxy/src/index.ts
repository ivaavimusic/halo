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
    headers.set("x-marc-client-ip", ip);
    if (env.MARC_PROXY_KEY) headers.set("x-marc-proxy-key", env.MARC_PROXY_KEY);

    let body: ArrayBuffer | undefined;
    if (request.method === "POST") {
      if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY) return error(413, "request too large");
      body = await request.arrayBuffer();
      if (body.byteLength > MAX_BODY) return error(413, "request too large");
      const { success } = await env.DECIDE_LIMIT.limit({ key: ip });
      if (!success) return error(429, "rate limit: too many decisions from this address");
    }

    const upstream = await fetch(env.UPSTREAM + url.pathname, { method: request.method, headers, body });
    // Modal's CORS headers pass through unchanged, so the allowed origins live in one place (demo_modal.py).
    return new Response(upstream.body, { status: upstream.status, headers: upstream.headers });
  },
};
