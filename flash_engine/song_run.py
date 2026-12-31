"""서버 안에서 짧게(후렴까지) 여러 번 부르고, 그 생성 기록에 이어 끝까지 부른다.

    python3 song_run.py 작업.json 결과폴더 최대초

작업.json: short([{name, job}]), long([job], short와 같은 순서), own([{name, job}], 이어 부르지 않는 비교용), cut(이을 초)
이어 부르기가 한 번도 안 되면 긴 악보를 처음부터 두 번 부른다. 최대초가 지나면 새 노래를 시작하지 않는다.
"""
import json
import os
import subprocess
import sys
import time

import carry
import staged
from continue_test import folder, paused_long


def main(plan, out, most):
    t0, q = time.time(), json.load(open(plan))
    os.makedirs(out + "/sessions", exist_ok=True)
    env = dict(info=staged.call("/api/info"), acemusic=staged.run(["acemusic", "--version"]))

    def sing(j):
        if time.time() - t0 > most:
            print("GEN 시간이 다 되어 건너뜀", j["name"], flush=True)
            return False
        try:
            staged.make(j, out, env)
            f = f"{out}/{j['name']}"
            ok = json.load(open(f + ".json"))["status"] == "complete"
        except Exception as x:
            print("GEN ERR", j["name"], repr(x), flush=True)
            return False
        if ok:
            subprocess.run([sys.executable, "-c", "import sys,soundfile as S;a,r=S.read(sys.argv[1]);S.write(sys.argv[2],a,r,format='MP3',bitrate_mode='CONSTANT',compression_level=0.0)", f + ".flac", f + ".mp3"])
        return ok

    good = [sing(j) for j in q["short"]]
    n = 0
    for j, l, ok in zip(q["short"], q["long"], good):
        if not ok or time.time() - t0 > most:
            continue
        try:
            i = json.load(open(f"{out}/{j['name']}.json"))["id"]
            long = paused_long(l)
            time.sleep(1)
            print("GEN 옮김", j["name"], carry.carry(folder(i), folder(long)), flush=True)
            n += sing(dict(name=j["name"].split("_")[0] + "_완곡", retake=dict(id=long, seconds=q["cut"], seed=l["seed"])))
        except Exception as x:
            print("GEN ERR 이어 부르기", j["name"], repr(x), flush=True)
    if not n:
        for k, l in enumerate(q["long"][:2]):
            sing(dict(name=f"D{k + 1}_처음부터완곡", job=l))
    for j in q["own"]:
        sing(j)
    print("GEN 모두 끝", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
