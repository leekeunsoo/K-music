"""완성 음원 검사. 좋고 나쁨은 사람 귀가 정하고, 여기서는 고장과 밋밋함의 신호만 잡는다."""
import subprocess
import numpy as np
import soundfile as sf
from scipy import signal
from .mix import loud
from .render import DRUMS, SR


def clashes(song, parts):
    """센 박에서 시작해 1박 이상 끄는 음 가운데, 화음 음과 반음으로 부딪히는 것."""
    bad = []
    for name, part in parts.items():
        if name in DRUMS:
            continue
        for t, d, p, _ in part.notes:
            q = round(t * 4) / 4
            if d < .9 or q % 1 or q // 4 >= len(song.bars):
                continue
            c = song.bars[int(q // 4)].at(q % 4)
            pcs = {*c.tones, c.bass}
            if p % 12 not in pcs and (p - 1) % 12 in pcs:
                bad.append((name, int(q // 4) + 1, q % 4 + 1, p, c.name))
    return bad


def report(song, parts, y, mp3):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", mp3, "-f", "f32le", "-ar", str(SR), "-ac", "2", "-"],
                         check=True, capture_output=True).stdout
    dec = np.frombuffer(raw, "<f4").reshape(-1, 2).astype(float)
    tp = 20 * np.log10(np.abs(signal.resample_poly(dec, 4, 1, axis=0)).max())
    beat = 60 / song.bpm * SR
    secs = {}
    for b in song.bars:
        lo, hi = secs.get(b.sec, (b.t, b.t + 4))
        secs[b.sec] = (lo, b.t + 4)
    level = {k: round(loud(y[int(a * beat):int(z * beat)]), 1) for k, (a, z) in secs.items()}
    first = {}
    for b in song.bars:
        first.setdefault(b.kind, b.sec)
    gap = round(level[first["후렴"]] - level[first["절"]], 1) if {"후렴", "절"} <= set(first) else None
    f, p = signal.welch(y.mean(1), SR, nperseg=8192)
    band = lambda a, z: 10 * np.log10(p[(f >= a) & (f < z)].sum() / p.sum())
    m, s = y.mean(1), (y[:, 0] - y[:, 1]) / 2
    return {
        "악보 길이(초)": round(song.seconds, 2), "여운 포함(초)": round(len(dec) / SR, 2),
        "크기 LUFS": round(loud(dec), 1), "최고점 dBTP": round(tp, 2),
        "구간별 크기": level, "후렴-절 차이 dB": gap,
        "대역 비중 dB": {n: round(band(a, z), 1) for n, a, z in
                     (("저음 30-120", 30, 120), ("중저 120-500", 120, 500), ("중 500-2k", 500, 2000),
                      ("중고 2k-6k", 2000, 6000), ("고음 6k-16k", 6000, 16000))},
        "좌우 폭(옆/가운데)": round(float(np.sqrt((s ** 2).mean() / (m ** 2).mean())), 2),
        "모노 상관": round(float(np.corrcoef(y.T)[0, 1]), 2),
        "화음 충돌": clashes(song, parts), "트랙 수": sum(bool(p.notes or p.strokes) for p in parts.values()),
        "음표 수": sum(len(p.notes) + len(p.strokes) for p in parts.values())}
