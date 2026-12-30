"""가사 한 편으로 노래를 작곡한다.

    python3 compose.py 가사.txt 결과폴더 --style trot|ballad [--voice 남|여] [--mode major|minor] [--key 0~11] [--bpm 128]
                       [--seeds 1-16] [--keep 3] [--band ../band_engine --instruments 악기폴더]

씨앗마다 한 곡을 지어 점수가 좋은 --keep곡을 남긴다. --band와 --instruments를 주면 가락을 악기로 연주하고 반주를 붙인 MP3까지 만든다.
"""
import argparse
from pathlib import Path

from kcompose import export, song

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("lyrics", type=Path); a.add_argument("out", type=Path)
    a.add_argument("--style", choices=("trot", "ballad"), required=True)
    a.add_argument("--voice", choices=("남", "여"), default="남"); a.add_argument("--mode", choices=("major", "minor"))
    a.add_argument("--key", type=int); a.add_argument("--bpm", type=int); a.add_argument("--title")
    a.add_argument("--seeds", default="1-8"); a.add_argument("--keep", type=int, default=1); a.add_argument("--band", type=Path)
    a.add_argument("--instruments", type=Path)
    a = a.parse_args()
    if bool(a.band) != bool(a.instruments):
        raise SystemExit("--band와 --instruments는 함께 주어야 합니다")
    lo, _, hi = a.seeds.partition("-")
    title = a.title or a.lyrics.stem
    got = song.best_of(a.lyrics.read_text(encoding="utf-8"), title, a.style, range(int(lo), int(hi or lo) + 1),
                       voice=a.voice, mode=a.mode, key=a.key, bpm=a.bpm)
    for t in got[:a.keep]:
        d = a.out / f"{title}_{t.seed}"
        export.save(t, d)
        print(f"{d}: {export.NAME[t.key]} {t.mode}, {t.bpm}, {t.seconds:.0f}초, 점수 {t.score}")
        if a.band:
            import listen
            print(listen.make(t, d, a.band, a.instruments))
