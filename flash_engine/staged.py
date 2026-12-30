"""서버 안에서 돌며 몇 곡씩 나눠 부르고, 곡마다 생성 기록을 남긴다.

    python3 staged.py 첫묶음.json 결과폴더 다음묶음파일 기다릴초

한 묶음이 끝나면 '다음묶음파일'이 올 때까지 기다린다. 빈 목록([])이 오거나 시간이 다 되면 끝낸다.
기록: 시드와 설정, 넣은 캡션과 실제 쓰인 캡션, 넣은 악보와 엔진이 쓴 악보, 가사, 실제 길이, 판 번호와 장비,
걸린 시간과 비용, FLAC, SHA-256, 생성 중간 상태(토큰과 잠재 벡터).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

API, PER_HOUR = "http://127.0.0.1:23765", .59


def call(path, body=None, raw=False):
    r = urllib.request.Request(API + path, None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(r, timeout=300) as u:
            return u.read() if raw else json.load(u)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} {e.code} {e.read()[:300]}")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def make(q, out, env):
    f, t = f"{out}/{q['name']}", time.time()
    if os.path.exists(f + ".flac"):
        raise RuntimeError("같은 이름이 이미 있어 덮어쓰지 않는다")
    if "retake" in q:
        i = call(f"/api/sessions/{q['retake']['id']}/retake", {k: v for k, v in q["retake"].items() if k != "id"})["id"]
    else:
        i = call("/api/sessions", q["job"])["id"]
    while True:
        e = call(f"/api/sessions/{i}/events?since=0")
        if e["status"] in ("complete", "stopped", "failed"):
            break
        if time.time() - t > 400:
            raise RuntimeError("시간 초과")
        time.sleep(.5)
    ev = [x for x in e["events"] if x["event"] in ("error", "warning", "metadata", "fork", "plan")]
    rec = dict(name=q["name"], id=i, status=e["status"], job=q.get("job"), retake=q.get("retake"), events=ev,
               caption_used=next((x["metadata"].get("caption") for x in ev if x["event"] == "metadata"), None),
               environment=env,
               made_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)))
    if e["status"] == "complete":
        a = call(f"/api/sessions/{i}/flac", raw=True)
        open(f + ".flac.part", "wb").write(a)
        os.rename(f + ".flac.part", f + ".flac")
        rec["sha256"] = hashlib.sha256(a).hexdigest()
        folder = next(iter(glob.glob(f"/root/**/versions/{i}", recursive=True, include_hidden=True)), None)
        if folder:
            shutil.copytree(folder, f"{out}/sessions/{i}")
            rec["session"] = f"sessions/{i}"
            rec["seconds"] = os.path.getsize(folder + "/audio.f32") / 8 / 48000
    try:  # 악보가 없는 노래는 채보기가 없으면 실패한다. 음원을 저장한 뒤에 묻고, 실패해도 음원은 남긴다
        rec["score"] = call(f"/api/sessions/{i}/score", {}).get("abc")
    except Exception as x:
        rec["score"], rec["score_error"] = None, repr(x)[:300]
    rec["took"] = round(time.time() - t, 1)
    rec["cost_usd"] = round(rec["took"] / 3600 * PER_HOUR, 4)
    json.dump(rec, open(f + ".json.part", "w"), ensure_ascii=False, indent=1)
    os.rename(f + ".json.part", f + ".json")
    print("GEN", rec["status"], q["name"], rec["took"], rec.get("sha256", "")[:12], flush=True)


def main(first, out, nxt, wait):
    os.makedirs(out + "/sessions", exist_ok=True)
    info = call("/api/info")
    env = dict(acemusic=run(["acemusic", "--version"]), gpu=run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
               info={k: info.get(k) for k in ("readiness", "language_model", "audio_backend", "model", "version", "backend", "weight_precision")})
    jobs, k = json.load(open(first)), 1
    while jobs:
        for q in jobs:
            try:
                make(q, out, env)
            except Exception as x:
                print("GEN ERR", q["name"], x, flush=True)
        print("GEN 묶음 끝", k, flush=True)
        k, t = k + 1, time.time()
        while not os.path.exists(nxt) and time.time() - t < wait:
            time.sleep(1)
        if not os.path.exists(nxt):
            break
        jobs = json.load(open(nxt))
        os.remove(nxt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
