#!/usr/bin/env python3
"""GPU(Runpod) → Netlify 보관함 업로드 + 종단 검증 (표준 라이브러리만 사용).

사용 예:
  export VAULT_URL=https://<사이트>.netlify.app      # Runpod Secret/환경변수
  export VAULT_UPLOAD_KEY=...                         # Runpod Secret (쓰기 전용 키)
  python3 vault_push.py --song silent-days-20261214-01 --title "침묵의 날들" \
      /workspace/outputs/x/final.wav /workspace/outputs/x/final.mp3

원칙
- 로컬 파일은 절대 삭제·수정하지 않는다. 실패해도 /workspace에 그대로 남는다.
- 성공 판정 = (1) 조각별 SHA-256 서버 확인 (2) 서버가 저장본 전체 SHA-256 재계산 일치
              (3) 휴대폰과 같은 /v/ 경로로 실제 다운로드해 SHA-256 일치. 셋 다 통과해야 영수증 기록.
- 영수증: /workspace/riks/vault_receipts/<song>.json  (shutdown_gate.py가 이것을 확인)
"""
import argparse, hashlib, json, mimetypes, os, sys, time, urllib.error, urllib.parse, urllib.request

PART = 3 * 1024 * 1024
RECEIPTS = os.environ.get("VAULT_RECEIPTS", "/workspace/riks/vault_receipts")
MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".zip": "application/zip",
        ".mid": "audio/midi", ".midi": "audio/midi", ".json": "application/json", ".txt": "text/plain"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def call(base, key, op, params, data=b"", headers=None, tries=5):
    q = urllib.parse.urlencode({"op": op, **params})
    h = {"x-vault-key": key, "content-type": "application/octet-stream", **(headers or {})}
    last = None
    for i in range(tries):
        req = urllib.request.Request(f"{base}/api/vault/upload?{q}", data=data, headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            body = e.read()[:500]
            try:
                body = json.loads(body)
            except Exception:
                pass
            if e.code in (400, 401, 403, 409, 413, 422):  # 재시도해도 같은 결과
                return e.code, body
            last = f"HTTP {e.code} {body}"
        except Exception as e:  # 네트워크 오류
            last = repr(e)
        wait = 2 ** i
        log(f"  재시도 {i + 1}/{tries} ({last}) {wait}s 후")
        time.sleep(wait)
    return 0, {"error": last}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download_sha(url, tries=3):
    for i in range(tries):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=300) as r:
                for b in iter(lambda: r.read(1 << 20), b""):
                    h.update(b)
                    n += len(b)
            return n, h.hexdigest()
        except Exception as e:
            log(f"  다운로드 검증 재시도 {i + 1}/{tries}: {e!r}")
            time.sleep(2 ** i)
    return -1, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--song", required=True, help="영문·숫자·.-_ 만, 곡마다 고유 (확정 후 덮어쓰기 불가)")
    ap.add_argument("--title", default="")
    ap.add_argument("--skip-download-check", action="store_true", help="(비권장) 3단계 실제 다운로드 검증 생략")
    a = ap.parse_args()

    base = os.environ.get("VAULT_URL", "").rstrip("/")
    key = os.environ.get("VAULT_UPLOAD_KEY", "")
    local = base.startswith(("http://127.0.0.1", "http://localhost"))  # 로컬 시험용
    if not (base.startswith("https://") or local) or len(key) < 32:
        sys.exit("VAULT_URL(https) 또는 VAULT_UPLOAD_KEY 환경변수가 없습니다. 키를 명령줄에 쓰지 마세요.")

    metas = []
    for p in a.files:
        if not os.path.isfile(p):
            sys.exit(f"파일 없음: {p}")
        name = os.path.basename(p)
        size = os.path.getsize(p)
        ext = os.path.splitext(name)[1].lower()
        metas.append({"path": p, "name": name, "size": size, "sha256": sha256_file(p),
                      "mime": MIME.get(ext) or mimetypes.guess_type(name)[0] or "application/octet-stream",
                      "partSize": PART, "parts": max(1, -(-size // PART))})
        log(f"로컬 {name} {size:,}B sha256={metas[-1]['sha256'][:16]}…")

    for m in metas:
        with open(m["path"], "rb") as f:
            for i in range(m["parts"]):
                chunk = f.read(PART)
                st, body = call(base, key, "part", {"song": a.song, "file": m["name"], "idx": i}, chunk,
                                {"x-part-sha256": hashlib.sha256(chunk).hexdigest()})
                if st != 200:
                    sys.exit(f"[실패] 조각 업로드 {m['name']}#{i}: {st} {body}  (로컬 원본 보존됨)")
        log(f"  {m['name']} 조각 {m['parts']}개 전송")
        spec = {k: m[k] for k in ("size", "sha256", "parts", "partSize", "mime")}
        st, body = call(base, key, "verify", {"song": a.song, "file": m["name"]}, json.dumps(spec).encode(),
                        {"content-type": "application/json"})
        if st != 200 or not body.get("ok"):
            sys.exit(f"[실패] 서버 재계산 불일치 {m['name']}: {st} {body}  (로컬 원본 보존됨)")
        log(f"  서버 SHA-256 일치 {m['name']}")

    files = [{k: m[k] for k in ("name", "size", "sha256")} for m in metas]
    src = {"pod": os.environ.get("RUNPOD_POD_ID"), "paths": [m["path"] for m in metas]}
    st, body = call(base, key, "commit", {"song": a.song},
                    json.dumps({"title": a.title or a.song, "files": files, "source": src}).encode(),
                    {"content-type": "application/json"})
    if st != 200 or not body.get("ok"):
        sys.exit(f"[실패] 확정(commit): {st} {body}  (로컬 원본 보존됨)")
    log("보관함 확정 완료")

    checks = {}
    if not a.skip_download_check:
        for m in metas:
            n, sha = download_sha(base + body["check"][m["name"]])
            checks[m["name"]] = {"size": n, "sha256": sha, "ok": n == m["size"] and sha == m["sha256"]}
            log(f"  휴대폰 경로 다운로드 검증 {m['name']}: {'일치' if checks[m['name']]['ok'] else '불일치'}")
        if not all(c["ok"] for c in checks.values()):
            sys.exit("[실패] 다운로드 경로 검증 불일치 (보관함에는 확정됨, 로컬 원본 보존됨) — 영수증 미기록")

    os.makedirs(RECEIPTS, exist_ok=True)
    rec = {"song": a.song, "title": a.title, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "files": files, "downloadCheck": checks or "skipped", "vault": base}
    tmp = os.path.join(RECEIPTS, f".{a.song}.tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(RECEIPTS, f"{a.song}.json"))
    log(f"[성공] 영수증 기록 {RECEIPTS}/{a.song}.json")


if __name__ == "__main__":
    main()
