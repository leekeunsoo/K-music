"""반주 만들기.

    python make.py songs/trot.json 악기폴더 결과폴더 [--voice 노래.wav]

악기폴더는 get_instruments.sh로 받아 둔 곳이다. 결과는 MP3, WAV, 악기별 소리(*.dry.npy), 검사표.
한 번 만든 악기는 연주가 바뀌지 않으면 다시 만들지 않으므로, 악보의 edits로 한 악기만 고치면 섞기만 새로 한다.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path
import soundfile as sf
from kband import check, realise as R
from kband.arrange import Arranger
from kband.mix import mix
from kband.render import SR
from kband.song import Song



def credits(style, tracks):
    led = json.load(open(R.S.LEDGER, encoding="utf-8"))
    used = {R.REPO[k][0] for k in (R.kind_of(t, style) for t in tracks) if k}
    return "; ".join(c for u in sorted(used) for c in led[u]["credits"]) + ("; MuseScore General (MIT)" if None in {R.kind_of(t, style) for t in tracks} else "")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("song"), a.add_argument("instruments"), a.add_argument("out"), a.add_argument("--voice")
    a = a.parse_args()
    t0, song, out, name = time.time(), Song(a.song), Path(a.out), Path(a.song).stem
    out.mkdir(parents=True, exist_ok=True)
    arr = Arranger(song).run()
    stems = R.realise(song, arr.p, a.instruments, out / name)
    t1 = time.time()
    voice = None
    if a.voice:
        voice, sr = sf.read(a.voice, always_2d=True)
        if sr != SR:
            raise SystemExit("노래 파일은 48kHz여야 합니다")
        voice = voice[:, [0, -1]]
    y, _ = mix(song, stems, arr.fx, voice)
    wav, mp3 = out / f"{name}.wav", out / f"{name}.mp3"
    sf.write(wav, y, SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", "-metadata", f"title={song.title}",
                    "-metadata", "comment=" + credits(song.style, stems), mp3], check=True)
    rep = check.report(song, arr.p, y, mp3)
    rep["만든 시간(초)"] = {"연주": round(t1 - t0), "섞기와 검사": round(time.time() - t1)}
    (out / f"{name}_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
