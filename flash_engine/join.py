"""합격한 앞부분을 그대로 두고, 같은 악보로 새로 부른 완곡의 뒷부분을 이어 붙인다.

    python3 join.py 합격앞부분.flac 완곡.flac 이을시각(초) 결과.flac [밀림어림(초)]

두 음원은 처음부터 이을 자리까지 악보가 같아야 한다. 소리의 세기 변화를 맞대어 밀린 시간과 음량을 맞춘 뒤,
이을 시각부터 짧게 겹쳐 넘긴다. 박자 하나를 헷갈리지 않도록 가사 자리로 잰 밀림을 어림으로 줄 수 있다. 이을 시각 앞의 소리는 하나도 바꾸지 않는다.
"""
import sys

import numpy as np
import soundfile as sf

FADE = .35


def onset(x, s, hop=480):
    """10ms마다 대역별 세기가 커진 정도."""
    m = x.mean(1)
    n = (len(m) - 2048) // hop
    P = np.stack([np.abs(np.fft.rfft(m[i * hop:i * hop + 2048] * np.hanning(2048))) for i in range(n)])
    B = np.stack([P[:, a:b].sum(1) for a, b in ((1, 8), (8, 40), (40, 150), (150, 500))], 1)
    d = np.maximum(np.diff(np.log(B + 1e-3), axis=0), 0)
    return (d - d.mean(0)) / d.std(0)


def lag(a, b, s, at, near=None, span=12, most=100):
    """at 앞 span초에서 b가 a보다 늦은 시간(초)과 닮은 정도."""
    u, v = onset(a, s), onset(b, s)
    i, j = int((at - span) * 100), min(int(at * 100), len(u), len(v) - most)
    r = {k: float((u[i:j] * v[i + k:j + k]).mean()) for k in range(-most, most + 1) if near is None or abs(k / 100 - near) <= .12}
    k = max(r, key=r.get)
    return k / 100, r[k]


def join(a, b, s, at, near=None, voice=None, quiet=0):
    """voice는 b에서 분리한 보컬. 주면 b의 quiet초까지는 보컬을 빼서, 겹칠 때 두 사람이 부르는 것처럼 들리지 않게 한다."""
    k, r = lag(a, b, s, at, near)
    w = slice(int((at - 24) * s), int(at * s))
    g = np.sqrt((a[w] ** 2).mean() / (b[w.start + int(k * s):w.stop + int(k * s)] ** 2).mean())
    if voice is not None:
        m = np.interp(np.arange(len(b)) / s, [quiet, quiet + .1], [1, 0])[:, None]
        b = b - voice[:len(b)] * m
    n, d, f = int(at * s), int(k * s), int(FADE * s)
    tail = b[n + d:] * g
    t = np.linspace(0, np.pi / 2, f)[:, None]
    mid = a[n:n + f] * np.cos(t) + tail[:f] * np.sin(t)
    return np.concatenate((a[:n], mid, tail[f:])), dict(밀림=k, 닮음=round(r, 2), 음량dB=round(20 * np.log10(g), 1))


if __name__ == "__main__":
    a, s = sf.read(sys.argv[1], always_2d=True)
    b, s2 = sf.read(sys.argv[2], always_2d=True)
    assert s == s2
    x, info = join(a, b, s, float(sys.argv[3]), *map(float, sys.argv[5:6]))
    sf.write(sys.argv[4], x, s, subtype="PCM_24")
    print(info)
