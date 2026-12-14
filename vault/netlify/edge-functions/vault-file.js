// 서명 링크로 큰 음원을 스트리밍 (함수 응답 6MB/20MB 한도를 피하기 위해 엣지 사용)
// GET/HEAD /v/<song>/<file>?e=&s=[&dl=1]   Range 지원(모바일 재생·탐색용)
import { getStore } from "@netlify/blobs";
import { STORE, ID_RE, FILE_RE, env, partKey, verifyFileSig } from "../lib/common.mjs";

function plain(status, msg) {
  return new Response(msg, { status, headers: { "content-type": "text/plain; charset=utf-8", "cache-control": "no-store" } });
}

export default async (req) => {
  if (req.method !== "GET" && req.method !== "HEAD") return plain(405, "method");
  const u = new URL(req.url);
  const m = u.pathname.match(/^\/v\/([^/]+)\/([^/]+)$/);
  if (!m || !ID_RE.test(m[1]) || !FILE_RE.test(m[2])) return plain(404, "not found");
  const [, song, file] = m;
  if (!(await verifyFileSig(env("VAULT_SIGNING_KEY"), song, file, u.searchParams.get("e"), u.searchParams.get("s")))) {
    return plain(403, "링크가 만료되었습니다. 보관함 화면을 새로고침하세요.");
  }

  const store = getStore({ name: STORE, consistency: "strong" });
  const man = await store.get(`manifest/${song}`, { type: "json" });
  const f = man?.files?.find((x) => x.name === file);
  if (!f) return plain(404, "not found");

  const size = f.size;
  let start = 0, end = size - 1, status = 200;
  const range = req.headers.get("range");
  if (range) {
    const r = range.match(/^bytes=(\d*)-(\d*)$/);
    if (!r || (r[1] === "" && r[2] === "")) return plain(416, "bad range");
    if (r[1] === "") { start = Math.max(0, size - Number(r[2])); }
    else { start = Number(r[1]); if (r[2] !== "") end = Math.min(Number(r[2]), size - 1); }
    if (start > end || start >= size) {
      return new Response(null, { status: 416, headers: { "content-range": `bytes */${size}` } });
    }
    status = 206;
  }

  const headers = {
    "content-type": f.mime || "application/octet-stream",
    "accept-ranges": "bytes",
    "content-length": String(end - start + 1),
    "cache-control": "private, no-store",
    "x-content-sha256": f.sha256,
    "content-disposition": `${u.searchParams.get("dl") === "1" ? "attachment" : "inline"}; filename*=UTF-8''${encodeURIComponent(f.name)}`,
  };
  if (status === 206) headers["content-range"] = `bytes ${start}-${end}/${size}`;
  if (req.method === "HEAD") return new Response(null, { status, headers });

  const { readable, writable } = new TransformStream();
  (async () => {
    try {
      const ps = f.partSize;
      for (let i = Math.floor(start / ps); i <= Math.floor(end / ps); i++) {
        const p0 = i * ps, p1 = Math.min(p0 + ps, size) - 1;
        const a = Math.max(start, p0) - p0, b = Math.min(end, p1) - p0; // 조각 내부 구간
        const key = partKey(song, file, i);
        if (a === 0 && b === p1 - p0) {
          const s = await store.get(key, { type: "stream" });
          if (!s) throw new Error(`missing part ${i}`);
          await s.pipeTo(writable, { preventClose: true }); // 네이티브 파이프: 엣지 CPU 50ms 절약
        } else {
          const ab = await store.get(key, { type: "arrayBuffer" });
          if (!ab) throw new Error(`missing part ${i}`);
          const w = writable.getWriter();
          await w.write(new Uint8Array(ab, a, b - a + 1));
          w.releaseLock();
        }
      }
      await writable.close();
    } catch (e) {
      try { await writable.abort(e); } catch {}
    }
  })();
  return new Response(readable, { status, headers });
};

export const config = { path: "/v/*", method: ["GET", "HEAD"] };
