// GPU → 보관함 업로드 (쓰기 전용 키). 읽기·목록·삭제·덮어쓰기 불가.
// POST /api/vault/upload?op=part&song=&file=&idx=      본문: 원시 바이트(≤ 3 MiB), 헤더 x-part-sha256
// POST /api/vault/upload?op=verify&song=&file=         본문: {size, sha256, parts, partSize, mime}
// POST /api/vault/upload?op=commit&song=               본문: {title, files:[...], source}
import { getStore } from "@netlify/blobs";
import { createHash, timingSafeEqual } from "node:crypto";
import { STORE, ID_RE, FILE_RE, env, json, partKey, signFileUrl } from "../lib/common.mjs";

const MAX_PART = 3 * 1024 * 1024; // 함수 요청 한도 6MB(바이너리는 Base64로 약 4.5MB)보다 작게
const MIMES = new Set(["audio/wav", "audio/x-wav", "audio/mpeg", "audio/flac", "application/zip", "audio/midi", "application/json", "text/plain"]);

function authorized(req) {
  const key = env("VAULT_UPLOAD_KEY") || "";
  const got = req.headers.get("x-vault-key") || "";
  if (key.length < 32 || got.length !== key.length) return false;
  return timingSafeEqual(Buffer.from(got), Buffer.from(key));
}

export default async (req) => {
  if (req.method !== "POST") return json({ error: "method" }, 405);
  if (!authorized(req)) return json({ error: "unauthorized" }, 401);

  const u = new URL(req.url);
  const op = u.searchParams.get("op");
  const song = u.searchParams.get("song") || "";
  if (!ID_RE.test(song)) return json({ error: "bad_song_id" }, 400);
  const store = getStore({ name: STORE, consistency: "strong" });

  // 확정된 곡은 어떤 경우에도 수정 불가 (합격 음원 보호)
  const committed = await store.getMetadata(`manifest/${song}`);
  if (committed) return json({ error: "already_committed", song }, 409);

  if (op === "part") {
    const file = u.searchParams.get("file") || "";
    const idx = Number(u.searchParams.get("idx"));
    if (!FILE_RE.test(file) || !Number.isInteger(idx) || idx < 0 || idx > 99999) return json({ error: "bad_part" }, 400);
    const buf = Buffer.from(await req.arrayBuffer());
    if (buf.length === 0 || buf.length > MAX_PART) return json({ error: "bad_part_size", size: buf.length }, 413);
    const sha = createHash("sha256").update(buf).digest("hex");
    if (sha !== (req.headers.get("x-part-sha256") || "").toLowerCase()) return json({ error: "part_sha_mismatch", sha }, 422);
    await store.set(partKey(song, file, idx), buf, { metadata: { sha256: sha, size: buf.length } });
    return json({ ok: true, idx, size: buf.length, sha256: sha });
  }

  if (op === "verify") {
    // 서버에 저장된 조각을 다시 읽어 전체 SHA-256을 서버에서 직접 계산
    const file = u.searchParams.get("file") || "";
    if (!FILE_RE.test(file)) return json({ error: "bad_file" }, 400);
    const spec = await req.json();
    const h = createHash("sha256");
    let total = 0;
    for (let i = 0; i < spec.parts; i++) {
      const ab = await store.get(partKey(song, file, i), { type: "arrayBuffer" });
      if (!ab) return json({ ok: false, error: "missing_part", idx: i }, 422);
      const expectLen = i < spec.parts - 1 ? spec.partSize : spec.size - spec.partSize * (spec.parts - 1);
      if (ab.byteLength !== expectLen) return json({ ok: false, error: "part_len", idx: i, got: ab.byteLength, expectLen }, 422);
      h.update(Buffer.from(ab));
      total += ab.byteLength;
    }
    const sha = h.digest("hex");
    const ok = total === spec.size && sha === String(spec.sha256).toLowerCase();
    if (ok) {
      await store.setJSON(`verified/${song}/${file}`, {
        size: total, sha256: sha, parts: spec.parts, partSize: spec.partSize,
        mime: MIMES.has(spec.mime) ? spec.mime : "application/octet-stream", at: new Date().toISOString(),
      });
    }
    return json({ ok, size: total, sha256: sha }, ok ? 200 : 422);
  }

  if (op === "commit") {
    const body = await req.json();
    const files = [];
    for (const f of body.files || []) {
      if (!FILE_RE.test(f.name)) return json({ error: "bad_file", name: f.name }, 400);
      const v = await store.get(`verified/${song}/${f.name}`, { type: "json" });
      if (!v || v.sha256 !== String(f.sha256).toLowerCase() || v.size !== f.size) {
        return json({ ok: false, error: "not_verified", name: f.name }, 422);
      }
      files.push({ name: f.name, ...v });
    }
    if (files.length === 0) return json({ ok: false, error: "no_files" }, 400);
    const manifest = {
      song, title: String(body.title || song).slice(0, 120), createdAt: new Date().toISOString(),
      files, source: body.source ?? null, version: 1,
    };
    const res = await store.setJSON(`manifest/${song}`, manifest, { onlyIfNew: true });
    if (res && res.modified === false) return json({ error: "already_committed", song }, 409);
    // GPU 쪽 종단 검증용 단기 링크(10분)
    const key = env("VAULT_SIGNING_KEY");
    const check = {};
    for (const f of files) check[f.name] = await signFileUrl(key, song, f.name, 600);
    return json({ ok: true, manifest, check });
  }

  return json({ error: "bad_op" }, 400);
};

export const config = { path: "/api/vault/upload" };
