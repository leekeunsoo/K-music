"""가사가 붙은 악보를 PDF로 만든다. abcm2ps, rsvg-convert, 나눔 글꼴이 필요하다.  python3 sheet.py 결과폴더"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def make(folder):
    folder = Path(folder)
    text = (folder / "악보.abc").read_text(encoding="utf-8")
    fmt = "".join(f"%%{k}font NanumGothic {n}\n" for k, n in (("title", 20), ("vocal", 13), ("gchord", 12), ("parts", 13), ("tempo", 12)))
    pages = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "x.abc").write_text("%%encoding utf-8\n" + fmt + "%%staffsep 52\n%%vocalspace 24\n" + text, encoding="utf-8")
        r = subprocess.run(["abcm2ps", "-g", "-q", "-O", d / "p.svg", d / "x.abc"], capture_output=True, text=True)
        r2 = subprocess.run(["abcm2ps", "-v", "-O", d / "p.svg", d / "x.abc"], capture_output=True, text=True)
        pages = sorted(d.glob("p*.svg"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
        if not pages:
            raise RuntimeError(r.stderr + r2.stderr)
        out = next(folder.glob("*.mp3"), folder / "악보.mp3").with_name("가사악보.pdf")
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", out, *pages], check=True)
    return out, len(pages)


if __name__ == "__main__":
    print(*make(sys.argv[1]))
