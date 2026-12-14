// 외부 감시: 15분마다 Runpod Pod 상태 확인 → 최대 가동 시간 초과 시 Stop (Terminate는 절대 안 함)
// Pod 내부 종료 장치가 멈추거나 Pod가 응답 불능이어도 동작하는 2차 안전장치.
// 환경변수: RUNPOD_API_KEY(필수), WATCHDOG_MAX_MINUTES(기본 120), WATCHDOG_POD_IDS(쉼표, 비우면 전체),
//          WATCHDOG_DRY_RUN("1"이면 기록만, 기본 "1" — 실제 정지 시험 후 "0"으로 변경)
import { getStore } from "@netlify/blobs";
import { STORE, env } from "../lib/common.mjs";

const API = "https://rest.runpod.io/v1";

async function rp(path, init = {}) {
  const res = await fetch(`${API}${path}`, {
    ...init,
    headers: { authorization: `Bearer ${env("RUNPOD_API_KEY")}`, "content-type": "application/json", ...(init.headers || {}) },
    signal: AbortSignal.timeout(10000),
  });
  const text = await res.text();
  let body = null;
  try { body = JSON.parse(text); } catch { body = text.slice(0, 300); }
  return { status: res.status, body };
}

export default async () => {
  const store = getStore({ name: STORE, consistency: "strong" });
  const now = Date.now();
  const maxMin = Number(env("WATCHDOG_MAX_MINUTES") || 120);
  const dry = (env("WATCHDOG_DRY_RUN") ?? "1") !== "0";
  const only = (env("WATCHDOG_POD_IDS") || "").split(",").map((s) => s.trim()).filter(Boolean);
  const report = { at: new Date(now).toISOString(), dry, maxMin, pods: [], error: null };

  try {
    if (!env("RUNPOD_API_KEY")) throw new Error("RUNPOD_API_KEY not set");
    const list = await rp("/pods");
    if (list.status !== 200 || !Array.isArray(list.body)) throw new Error(`list pods HTTP ${list.status}`);

    for (const p of list.body) {
      if (only.length && !only.includes(p.id)) continue;
      const status = p.desiredStatus ?? p.status ?? "UNKNOWN";
      const seenKey = `ops/seen/${p.id}`;
      const item = { id: p.id, name: p.name, status, costPerHr: p.costPerHr ?? p.cost ?? null, action: "none" };

      if (status !== "RUNNING") {
        await store.delete(seenKey);
        report.pods.push(item);
        continue;
      }
      // 가동 시작 시각: API 값이 있으면 사용, 없으면 감시기가 처음 본 시각
      let startedMs = Date.parse(p.lastStartedAt ?? p.startedAt ?? "");
      const seen = await store.get(seenKey, { type: "json" });
      if (!seen) await store.setJSON(seenKey, { firstSeen: now });
      const firstSeen = seen?.firstSeen ?? now;
      if (!Number.isFinite(startedMs) || startedMs > now) startedMs = firstSeen;
      const runMin = Math.round((now - Math.min(startedMs, firstSeen)) / 60000);
      item.runMinutes = runMin;

      if (runMin >= maxMin) {
        if (dry) {
          item.action = "would_stop(dry_run)";
        } else {
          const r = await rp(`/pods/${p.id}/stop`, { method: "POST" });
          item.action = `stop HTTP ${r.status}`;
        }
      }
      report.pods.push(item);
    }
  } catch (e) {
    report.error = String(e.message || e);
  }

  await store.setJSON("ops/watchdog-last", report);
  if (report.error || report.pods.some((x) => x.action !== "none")) {
    await store.setJSON(`ops/watchdog-log/${report.at}`, report); // 조치·오류만 영구 기록
  }
  console.log(JSON.stringify(report));
};

export const config = { schedule: "*/15 * * * *" };
