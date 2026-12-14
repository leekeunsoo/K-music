// 소유자 기기 전용: 곡 목록 + 서명된 재생/다운로드 링크, 서버측 무결성 재검사, 감시 기록
// GET /api/vault/list
// GET /api/vault/check?song=&file=
import { getStore } from "@netlify/blobs";
import { createHash } from "node:crypto";
import { STORE, ID_RE, FILE_RE, env, json, partKey, signFileUrl, requireDevice } from "../lib/common.mjs";

const LINK_TTL = 12 * 3600;

export default async (req) => {
  const store = getStore({ name: STORE, consistency: "strong" });
  const dev = await requireDevice(req, store);
  if (!dev) return json({ error: "not_paired" }, 401);
  const u = new URL(req.url);
  const key = env("VAULT_SIGNING_KEY");

  if (u.pathname === "/api/vault/list") {
    const { blobs } = await store.list({ prefix: "manifest/" });
    const songs = [];
    for (const b of blobs) {
      const m = await store.get(b.key, { type: "json" });
      if (!m) continue;
      const files = [];
      for (const f of m.files) {
        const url = await signFileUrl(key, m.song, f.name, LINK_TTL);
        files.push({ name: f.name, mime: f.mime, size: f.size, sha256: f.sha256, play: url, download: `${url}&dl=1` });
      }
      songs.push({ song: m.song, title: m.title, createdAt: m.createdAt, files });
    }
    songs.sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)));
    const watchdog = await store.get("ops/watchdog-last", { type: "json" });
    return json({ songs, watchdog });
  }

  if (u.pathname === "/api/vault/check") {
    const song = u.searchParams.get("song") || "";
    const file = u.searchParams.get("file") || "";
    if (!ID_RE.test(song) || !FILE_RE.test(file)) return json({ error: "bad_id" }, 400);
    const m = await store.get(`manifest/${song}`, { type: "json" });
    const f = m?.files.find((x) => x.name === file);
    if (!f) return json({ error: "not_found" }, 404);
    const h = createHash("sha256");
    let total = 0;
    for (let i = 0; i < f.parts; i++) {
      const ab = await store.get(partKey(song, file, i), { type: "arrayBuffer" });
      if (!ab) return json({ ok: false, error: "missing_part", idx: i });
      h.update(Buffer.from(ab));
      total += ab.byteLength;
    }
    const sha = h.digest("hex");
    return json({ ok: sha === f.sha256 && total === f.size, size: total, sha256: sha, expected: f.sha256 });
  }

  return json({ error: "not_found" }, 404);
};

export const config = { path: ["/api/vault/list", "/api/vault/check"] };
