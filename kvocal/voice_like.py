"""같은 악보로 부른 두 보컬의 음색이 얼마나 비슷한지 잰다(작을수록 비슷함).

    python3 voice_like.py 기준보컬.wav 비교보컬.wav [...]

합격한 앞부분 뒤에 이을 완곡을 고를 때 쓴다. 6~65초를 견준다.
"""
import sys

import librosa
import numpy as np
import soundfile as sf


def f(p):
    x,s=sf.read(p,always_2d=True);m=librosa.resample(x.mean(1)[int(6*s):int(65.2*s)],orig_sr=s,target_sr=16000)
    M=librosa.feature.mfcc(y=m,sr=16000,n_mfcc=20,hop_length=320);e=librosa.feature.rms(y=m,hop_length=320)[0];n=min(len(e),M.shape[1]);k=e[:n]>np.percentile(e,40)
    P=np.abs(np.fft.rfft(m))**2;q=np.fft.rfftfreq(len(m),1/16000);b=[100,200,300,450,650,900,1300,1800,2500,3500,5000,7000]
    L=np.array([10*np.log10(P[(q>=u)&(q<v)].sum()) for u,v in zip(b,b[1:])]);return M[1:,:n][:,k].mean(1),M[1:,:n][:,k].std(1),L-L.mean()
r=f(sys.argv[1])
for n in sys.argv[2:]:
    q=f(n);print(n,'음색 거리',round(float(np.mean(np.abs(q[0]-r[0])/r[1])),3),'대역 차 dB',round(float(np.abs(q[2]-r[2]).mean()),2),np.round(q[2]-r[2],1).tolist())
