"""소리를 숫자로: 멜, 음높이, 세기, 숨소리 비율. 멜은 BigVGAN v2 44kHz/128밴드/512홉과 같은 규격이다."""
import numpy as np
import soundfile as sf
import torch

SR, HOP, NFFT, MELS = 44100, 512, 2048, 128
FPS = SR / HOP


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x


def filterbank():
    """슬레이니 눈금 멜 필터(면적 1로 맞춤)."""
    lin = 200 / 3
    to = lambda f: np.where(f < 1000, f / lin, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27))
    fr = lambda m: np.where(m < 15, m * lin, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    e = fr(np.linspace(0, to(np.array(SR / 2)), MELS + 2))
    f = np.linspace(0, SR / 2, NFFT // 2 + 1)
    up, dn = (f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None]
    return (np.maximum(0, np.minimum(up, dn)) * (2 / (e[2:] - e[:-2]))[:, None]).astype("float32")


FB = torch.from_numpy(filterbank())


def spec(x):
    x = torch.as_tensor(x)
    p = (NFFT - HOP) // 2
    x = torch.nn.functional.pad(x[None, None], (p, p), "reflect")[0, 0]
    s = torch.stft(x, NFFT, HOP, window=torch.hann_window(NFFT), center=False, return_complex=True)
    return (s.real ** 2 + s.imag ** 2 + 1e-9).sqrt()


def mel(x):
    return torch.log((FB @ spec(x)).clamp(min=1e-5)).T.numpy()       # [프레임, 128]


def f0(x, guide, span=7.):
    """악보 음높이(guide, 프레임마다 MIDI, 쉼은 0) 가까이에서만 찾는 자기상관 음높이. 옥타브 실수를 막는다.

    돌려주는 값: MIDI 음높이(소리가 울리지 않으면 0), 울림 정도 0~1
    """
    W, T = 2048, len(guide)
    y = np.pad(np.asarray(x, "float64"), (W, 2 * W))
    pit, con = np.zeros(T), np.zeros(T)
    for t0 in range(0, T, 512):
        ix = np.arange(t0, min(T, t0 + 512))
        c = ix * HOP + HOP // 2 + W // 2
        fr = y[c[:, None] + np.arange(2 * W)]
        fr = fr - fr.mean(1, keepdims=True)
        A = np.fft.rfft(fr[:, :W], 4 * W)
        ac = np.fft.irfft(np.conj(A) * np.fft.rfft(fr, 4 * W), 4 * W)[:, :W]
        cs = np.cumsum(np.pad(fr ** 2, ((0, 0), (1, 0))), 1)
        en = cs[:, W:2 * W] - cs[:, :W]
        nac = ac / np.sqrt(en[:, :1] * en + 1e-9)
        for r, t in enumerate(ix):
            if not guide[t] or en[r, 0] < 1e-4:
                continue
            lo, hi = (SR / (440 * 2 ** ((guide[t] + s - 69) / 12)) for s in (span, -span))
            lo, hi = max(2, int(lo)), min(W - 2, int(hi) + 1)
            k = lo + int(np.argmax(nac[r, lo:hi]))
            a, b, d = nac[r, k - 1:k + 2]
            q = k + (.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d < 0 else 0)
            con[t] = max(0, b)
            if b > .5:
                pit[t] = 69 + 12 * np.log2(SR / q / 440)
    return pit, con


def fill(p, guide):
    """울리지 않는 곳을 이웃 음높이로 메운다."""
    v = p > 0
    return np.interp(np.arange(len(p)), np.flatnonzero(v), p[v]) if v.any() else guide.copy()


def energy(m):
    return np.log(np.exp(m).mean(1) + 1e-5)


def griffinlim(m, it=60):
    """시험용 소리 확인. 실제 노래에는 보코더(BigVGAN, MIT)를 쓴다."""
    S = (torch.linalg.pinv(FB) @ torch.exp(torch.as_tensor(m).T)).clamp(min=1e-5)
    w, a = torch.hann_window(NFFT), torch.rand(S.shape, generator=torch.Generator().manual_seed(0)) * 6.283
    n = HOP * (S.shape[1] - 1)
    for _ in range(it):
        x = torch.istft(torch.polar(S, a), NFFT, HOP, window=w, length=n)
        a = torch.stft(x, NFFT, HOP, window=w, return_complex=True).angle()
    return x.numpy()


def comb(midi):
    """음높이만으로 정해지는 배음 무늬의 멜. 모델이 어느 자리에 배음이 서는지 처음부터 배우지 않아도 되게 알려 준다."""
    df = SR / NFFT
    f = (440 * 2 ** ((midi - 69) / 12))[..., None]
    k = torch.arange(NFFT // 2 + 1, device=midi.device) * df
    h = (k / f).round().clamp(min=1)
    x = (k - h * f).abs() / df                                       # 가장 가까운 배음까지 몇 칸인지
    y = torch.sinc(x) / (1 - x ** 2).where((1 - x ** 2).abs() > 1e-3, torch.full_like(x, 1e-3))
    y = torch.where((x - 1).abs() < .05, torch.full_like(x, .5), y.abs()) * (x < 2)
    return torch.log(y @ FB.to(midi.device).T * 50 + 1e-3)
