"""권리 대장: 장부에 '허용'으로 적힌 악기 파일만, 내용까지 같을 때 연주에 쓴다."""
import hashlib
import json
from pathlib import Path

LEDGER = Path(__file__).parent.parent / "instruments.json"


class RightsError(RuntimeError):
    pass


def cleared(name, ledger=LEDGER):
    e = json.load(open(ledger, encoding="utf-8"))["instruments"].get(name)
    if not e or e.get("status") != "allowed":
        raise RightsError(f"권리 확인이 끝나지 않은 악기: {name}")
    p = Path(e["path"])
    if not p.exists():
        raise RightsError(f"악기 파일이 없음: {p} ({e['install']})")
    with open(p, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != e["sha256"]:
            raise RightsError(f"장부에 적힌 것과 다른 악기 파일: {p}")
    return p
