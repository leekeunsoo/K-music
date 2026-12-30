"""서버 안에서 돌며 합격본의 목소리로 이어 부르는 시험(A)과 목소리 참조 시험(B)을 한다.

    python3 continue_test.py 시험.json 결과폴더 최대초

시험.json: source(합격 음원), sha256, vocal(분리한 보컬 opus), short(합격본 작업), long(긴 악보 작업),
cuts([[이을 초, 시드], ...]), voice(start, lyrics, job, seeds)
source 대신 session(생성 기록 폴더)을 주면 음원을 다시 읽지 않고 그 기록에 바로 이어 부른다. 이때 audio와 sha256이
있으면 합격한 음원의 해시를 먼저 확인한다. voice는 없어도 된다.
source를 쓸 때는 이미 음원을 토큰으로 바꾸는 인코더가 깔려 있어야 한다(acemusic setup --audio-encoder). 내부 시험용이다.
"""
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request

import carry
import staged
from staged import API, call


def folder(i):
    return next(iter(glob.glob(f"/root/**/versions/{i}", recursive=True, include_hidden=True)))


def upload(path):
    r = urllib.request.Request(API + "/api/library/upload", open(path, "rb").read(), {"X-Filename": "source.flac"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    return d.get("id") or d["song"]["id"]


def paused_long(job, limit=150):
    """긴 악보의 작업을 시작해 첫 소리가 나오면 멈춘다. 지시문만 필요하다."""
    i, t, off = call("/api/sessions", job)["id"], time.time(), False
    while time.time() - t < limit:
        e = call(f"/api/sessions/{i}/events?since=0")
        if e["status"] in ("paused", "complete"):
            return i
        if e["status"] == "failed":
            raise RuntimeError("긴 작업 실패")
        if not off and any(x["event"] == "audio" for x in e["events"]):
            call(f"/api/sessions/{i}/pause", {})
            off = True
        time.sleep(.3)
    raise RuntimeError("긴 작업이 멈추지 않는다")


def main(plan, out, most):
    t0, q, env = time.time(), json.load(open(plan)), dict(info=call("/api/info"))
    os.makedirs(out + "/sessions", exist_ok=True)
    a = open(q.get("source") or q["audio"], "rb").read()
    assert hashlib.sha256(a).hexdigest() == q["sha256"], "합격본의 해시가 다르다"
    if "session" in q:
        base = q["session"]
        print("GEN 저장된 생성 기록", carry.newest(base).name, flush=True)
    else:
        src = upload(q["source"])
        call(f"/api/sessions/{src}/song", {"caption": q["short"]["caption"], "lyrics": q["short"]["lyrics"]})
        print("GEN 인코딩", call(f"/api/sessions/{src}/encode", {}), flush=True)
        base = folder(src)
    todo = []
    try:
        long = paused_long(q["long"])
        time.sleep(1)
        print("GEN 옮김", carry.carry(base, folder(long)), flush=True)
        todo += [dict(name=f"A{int(c)}_{k + 1}", retake=dict(id=long, seconds=c, seed=s)) for k, (c, s) in enumerate(q["cuts"])]
    except Exception as x:
        print("GEN ERR 이어 부르기 준비", repr(x), flush=True)
    v = q.get("voice")
    try:
        if not v:
            raise LookupError
        d = folder(src)
        os.makedirs(d + "/stems", exist_ok=True)
        shutil.copy(q["vocal"], d + "/stems/vocals.opus")
        json.dump({"status": "complete", "scale": 1.0, "stems": [{"name": "vocals"}]}, open(d + "/stems.json", "w"))
        r = call(f"/api/sessions/{src}/reference", {"kind": "voice", "start": v["start"], "lyrics": v["lyrics"]})
        print("GEN 참조", json.dumps(r, ensure_ascii=False)[:300], flush=True)
        todo += [dict(name=f"B_{k + 1}", job={**v["job"], "voice": src, "seed": s}) for k, s in enumerate(v["seeds"])]
    except LookupError:
        pass
    except Exception as x:
        print("GEN ERR 참조", repr(x), flush=True)
    for j in todo:
        if time.time() - t0 > most:
            print("GEN 시간이 다 되어 멈춤", flush=True)
            break
        try:
            staged.make(j, out, env)
        except Exception as x:
            print("GEN ERR", j["name"], repr(x), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
