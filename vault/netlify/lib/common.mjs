// 함수(Node)와 엣지(Deno)에서 함께 쓰는 서명·검증 도구. Web Crypto만 사용.
export const STORE = "kmusic-vault";
export const ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/;
export const FILE_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/;
export const COOKIE = "kmv";

const enc = new TextEncoder();

function b64url(bytes) {
  let s = "";
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export async function hmac(key, msg) {
  if (!key || key.length < 32) throw new Error("VAULT_SIGNING_KEY missing or too short");
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return b64url(new Uint8Array(await crypto.subtle.sign("HMAC", k, enc.encode(msg))));
}

export function safeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return r === 0;
}

export function randomId(nBytes = 16) {
  return b64url(crypto.getRandomValues(new Uint8Array(nBytes)));
}

// 파일 링크 서명: /v/<song>/<file>?e=<만료초>&s=<서명>
export async function signFileUrl(key, song, file, ttlSec) {
  const e = Math.floor(Date.now() / 1000) + ttlSec;
  const s = await hmac(key, `file:${song}/${file}:${e}`);
  return `/v/${song}/${file}?e=${e}&s=${s}`;
}

export async function verifyFileSig(key, song, file, e, s) {
  const exp = Number(e);
  if (!Number.isInteger(exp) || exp < Math.floor(Date.now() / 1000)) return false;
  return safeEqual(await hmac(key, `file:${song}/${file}:${exp}`), String(s || ""));
}

// 기기 쿠키: <deviceId>.<발급초>.<서명>
export async function makeDeviceCookie(key, deviceId) {
  const t = Math.floor(Date.now() / 1000);
  return `${deviceId}.${t}.${await hmac(key, `dev:${deviceId}.${t}`)}`;
}

export async function readDeviceCookie(key, req) {
  const raw = req.headers.get("cookie") || "";
  const m = raw.match(new RegExp(`(?:^|;\\s*)${COOKIE}=([A-Za-z0-9_-]+)\\.(\\d+)\\.([A-Za-z0-9_-]+)`));
  if (!m) return null;
  const [, id, t, s] = m;
  if (!safeEqual(await hmac(key, `dev:${id}.${t}`), s)) return null;
  return { deviceId: id, issued: Number(t) };
}

export function partKey(song, file, idx) {
  return `parts/${song}/${file}/${String(idx).padStart(5, "0")}`;
}

export function json(data, status = 200, extra = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...extra },
  });
}

export function env(name) {
  const v = globalThis.Netlify?.env?.get?.(name);
  return v !== undefined && v !== null ? v : globalThis.process?.env?.[name];
}

// 소유자 기기 확인: 서명된 쿠키 + 폐기되지 않은 등록 기기
export async function requireDevice(req, store) {
  const dev = await readDeviceCookie(env("VAULT_SIGNING_KEY"), req);
  if (!dev) return null;
  const rec = await store.get(`auth/devices/${dev.deviceId}`, { type: "json" });
  if (!rec || rec.revoked) return null;
  return { ...dev, rec };
}
