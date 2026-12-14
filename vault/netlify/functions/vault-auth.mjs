// 최초 1회 기기 등록(소유자 암호) → 400일 유지 쿠키. 이후 암호 재입력 없음.
// POST /api/pair   {passphrase, label}
// GET  /api/me
// POST /api/devices/revoke {deviceId}   (등록된 기기에서만)
import { getStore } from "@netlify/blobs";
import { scryptSync, timingSafeEqual } from "node:crypto";
import { STORE, COOKIE, env, json, randomId, makeDeviceCookie, requireDevice } from "../lib/common.mjs";

const MAX_FAIL_PER_HOUR = 10;
const COOKIE_MAX_AGE = 400 * 24 * 3600; // Chrome 상한 400일

// OWNER_PASS_HASH 형식: scrypt$N$r$p$<salt base64>$<hash base64>  (tools/make_secrets.py가 생성)
function checkPass(pass, spec) {
  const parts = String(spec || "").split("$");
  if (parts.length !== 6 || parts[0] !== "scrypt") return false;
  const [, N, r, p, saltB64, hashB64] = parts;
  const expect = Buffer.from(hashB64, "base64");
  const got = scryptSync(String(pass).normalize("NFC"), Buffer.from(saltB64, "base64"), expect.length, {
    N: Number(N), r: Number(r), p: Number(p), maxmem: 64 * 1024 * 1024,
  });
  return got.length === expect.length && timingSafeEqual(got, expect);
}

export default async (req) => {
  const store = getStore({ name: STORE, consistency: "strong" });
  const path = new URL(req.url).pathname;

  if (path === "/api/me" && req.method === "GET") {
    const dev = await requireDevice(req, store);
    return json({ paired: !!dev, deviceId: dev?.deviceId ?? null });
  }

  if (path === "/api/pair" && req.method === "POST") {
    const hour = new Date().toISOString().slice(0, 13);
    const failKey = `auth/fail/${hour}`;
    const fails = (await store.get(failKey, { type: "json" }))?.n ?? 0;
    if (fails >= MAX_FAIL_PER_HOUR) return json({ ok: false, error: "too_many_attempts" }, 429);

    let body = {};
    try { body = await req.json(); } catch {}
    if (!checkPass(body.passphrase ?? "", env("OWNER_PASS_HASH"))) {
      await store.setJSON(failKey, { n: fails + 1 });
      return json({ ok: false, error: "wrong_passphrase" }, 401);
    }
    const deviceId = randomId(12);
    await store.setJSON(`auth/devices/${deviceId}`, {
      createdAt: new Date().toISOString(),
      label: String(body.label || "").slice(0, 40),
      ua: (req.headers.get("user-agent") || "").slice(0, 200),
      revoked: false,
    });
    const value = await makeDeviceCookie(env("VAULT_SIGNING_KEY"), deviceId);
    return json({ ok: true, deviceId }, 200, {
      "set-cookie": `${COOKIE}=${value}; Max-Age=${COOKIE_MAX_AGE}; Path=/; HttpOnly; Secure; SameSite=Lax`,
    });
  }

  if (path === "/api/devices/revoke" && req.method === "POST") {
    const dev = await requireDevice(req, store);
    if (!dev) return json({ ok: false, error: "not_paired" }, 401);
    let body = {};
    try { body = await req.json(); } catch {}
    const id = String(body.deviceId || dev.deviceId);
    const rec = await store.get(`auth/devices/${id}`, { type: "json" });
    if (!rec) return json({ ok: false, error: "unknown_device" }, 404);
    await store.setJSON(`auth/devices/${id}`, { ...rec, revoked: true, revokedAt: new Date().toISOString() });
    return json({ ok: true });
  }

  return json({ error: "not_found" }, 404);
};

export const config = { path: ["/api/me", "/api/pair", "/api/devices/revoke"] };
