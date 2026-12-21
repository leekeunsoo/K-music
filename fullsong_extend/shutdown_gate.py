#!/usr/bin/env python3
"""Runpod Pod 자동 종료 장치 (Pod 내부, 1차 안전장치). 표준 라이브러리만 사용.

Pod 시작 직후 백그라운드로 실행:
  nohup python3 /workspace/riks/shutdown_gate.py --hard-min 90 --idle-min 15 \
        --expect silent-days-20261214-01 >> /workspace/riks/gate.log 2>&1 &

정지 조건 (먼저 오는 것)
  1) --expect로 지정한 곡의 영수증(vault_push.py 성공)이 모두 생김 → 60초 후 정지
  2) GPU 사용률 < 5% 가 --idle-min 분 연속, 그리고 /workspace/riks/BUSY 파일 없음 → 정지
  3) --hard-min 분 경과 → 업로드 여부와 관계없이 무조건 정지 (음원은 /workspace에 남음)

안전 규칙
  - 오직 "stop"만 호출. terminate/delete 코드는 없다.
  - 자기 Pod(RUNPOD_POD_ID)만 대상. 키는 Runpod이 Pod에 넣어주는 RUNPOD_API_KEY(Pod 범위)를 읽기만 함.
  - 파일 삭제 없음. 결과물은 반드시 /workspace 아래에 저장할 것 (Stop 시 컨테이너 디스크는 지워짐).
  - Pod 내부에서는 자기 정지를 끝까지 확인할 수 없으므로(정지되면 이 프로세스도 사라짐)
    최종 확인은 외부 감시(Netlify runpod-watchdog)와 Runpod 콘솔의 EXITED 표시로 한다.
"""
import argparse, fcntl, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request

RIKS = os.environ.get("RIKS_DIR", "/workspace/riks")
RECEIPTS = os.environ.get("VAULT_RECEIPTS", f"{RIKS}/vault_receipts")
BUSY = f"{RIKS}/BUSY"


def log(msg, **kw):
    print(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "msg": msg, **kw}, ensure_ascii=False), flush=True)


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        vals = [int(x) for x in out.split() if x.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def http(method, url, key, body=None):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"authorization": f"Bearer {key}", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:
        return repr(e)


def stop_self(dry):
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod or not key:
        log("RUNPOD_POD_ID/RUNPOD_API_KEY 없음 — 외부 감시에 맡김")
        return False
    if dry:
        log("DRY-RUN: 여기서 정지했을 것", pod=pod)
        return True
    os.sync()
    attempts = [
        ("rest.v1", lambda: http("POST", f"https://rest.runpod.io/v1/pods/{pod}/stop", key)),
        ("api.v2", lambda: http("POST", f"https://api.runpod.io/v2/pods/{pod}/action", key, {"action": "stop"})),
    ]
    if shutil.which("runpodctl"):
        attempts.append(("runpodctl", lambda: subprocess.run(["runpodctl", "stop", "pod", pod],
                                                             capture_output=True, text=True, timeout=30).returncode))
    for name, fn in attempts:
        res = fn()
        log("stop 시도", via=name, result=res)
        if res in (200, 0):
            return True
    return False


def receipts_done(expect):
    return all(os.path.isfile(os.path.join(RECEIPTS, f"{s}.json")) for s in expect)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-min", type=float, default=90)
    ap.add_argument("--idle-min", type=float, default=15)
    ap.add_argument("--expect", nargs="*", default=[], help="영수증을 기다릴 곡 ID들")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.makedirs(RIKS, exist_ok=True)
    lock = open(f"{RIKS}/.gate.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("이미 다른 shutdown_gate가 실행 중입니다.")

    t0 = time.time()
    hard = t0 + a.hard_min * 60
    idle_since = None
    log("gate 시작", hard_min=a.hard_min, idle_min=a.idle_min, expect=a.expect, dry=a.dry_run,
        pod=os.environ.get("RUNPOD_POD_ID"))

    while True:
        now = time.time()
        reason = None
        if now >= hard:
            reason = "hard_deadline"
        elif a.expect and receipts_done(a.expect):
            log("영수증 모두 확인, 60초 후 정지")
            time.sleep(60)
            reason = "receipts_ok"
        else:
            u = gpu_util()
            if u is not None and u < 5 and not os.path.exists(BUSY):
                idle_since = idle_since or now
                if now - idle_since >= a.idle_min * 60:
                    reason = "idle"
            else:
                idle_since = None
        if reason:
            pending = [s for s in a.expect if not os.path.isfile(os.path.join(RECEIPTS, f"{s}.json"))]
            log("정지 결정", reason=reason, not_uploaded=pending,
                note="미업로드 곡은 /workspace에 보존됨" if pending else "")
            if stop_self(a.dry_run):
                if a.dry_run:
                    return
                time.sleep(120)  # 정상이면 이 사이에 Pod가 꺼짐
            log("정지 실패 또는 지연 — 60초 후 재시도 (외부 감시도 동작 중)")
            time.sleep(60)
            continue
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
