"""권리 장부. 허락이 글로 확인되지 않은 자료는 학습에도, 발매용 노래에도 쓰지 못하게 막는다.

    python3 rights.py                 # 장부를 표로 보기

rights.json의 한 자료:
    {"name": 이름, "ask": 문의처, "credit": 출처 표시 문구, "proof": 허락 글 파일, "proof_sha256": 그 파일의 해시,
     "ok": {권리: true | false | null}}          null은 아직 모름. 모르면 막는다.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = {"train_kr": "국내 서버 학습", "train_abroad": "해외 서버 학습", "service": "학습한 모델로 상업 서비스",
        "sell_model": "모델 가중치 판매와 해외 이전", "sell_song": "만든 노래 판매와 유튜브 수익", "voice": "가수 음색 이용"}
RELEASE = ("sell_song", "voice")
PLACES = {"kr": "train_kr", "abroad": "train_abroad"}


class Blocked(PermissionError):
    pass


def book(path=None):
    path = path or os.environ.get("KM_RIGHTS") or os.path.join(HERE, "rights.json")
    return json.load(open(path, encoding="utf-8")), os.path.dirname(os.path.abspath(path))


def need(name, keys, path=None):
    """이 자료에 keys 권리가 모두 확인됐는지 본다. 아니면 까닭을 적어 막는다."""
    b, root = book(path)
    if name not in b:
        raise Blocked(f"'{name}': 권리 장부에 없는 자료라 쓸 수 없습니다")
    r = b[name]
    no = [KEYS[k] + (" 금지" if r["ok"].get(k) is False else " 미확인") for k in keys if r["ok"].get(k) is not True]
    if no:
        raise Blocked(f"{r['name']}: " + ", ".join(no))
    f = os.path.join(root, r.get("proof") or "")
    if not r.get("proof") or not os.path.isfile(f):
        raise Blocked(f"{r['name']}: 허락을 확인한 글(proof)이 없습니다")
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != r.get("proof_sha256"):
        raise Blocked(f"{r['name']}: 허락 글이 장부에 적은 것과 다릅니다")
    return r


def train_ok(names, place, path=None):
    if place not in PLACES:
        raise Blocked("학습하는 곳을 kr(국내) 또는 abroad(해외)로 적어야 합니다")
    return {n: need(n, [PLACES[place]], path)["credit"] for n in sorted(set(names))}


def release_ok(names, path=None):
    """발매용 노래를 만들어도 되는지. 모델이 배운 자료 모두에 권리가 있어야 한다."""
    if not names:
        raise Blocked("무엇으로 학습했는지 기록이 없는 모델이라 발매용으로 쓸 수 없습니다")
    return [need(n, RELEASE, path)["credit"] for n in sorted(set(names))]


if __name__ == "__main__":
    for k, r in book(*sys.argv[1:2])[0].items():
        print(f"\n[{k}] {r['name']}")
        for a, t in KEYS.items():
            print("  ", {True: "허락", False: "금지", None: "미확인"}[r["ok"].get(a)], t)
