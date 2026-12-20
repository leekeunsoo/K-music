import numpy as np, librosa, soundfile as sf, json
from scipy.signal import stft, istft
from scipy.ndimage import median_filter, uniform_filter1d, maximum_filter1d
sr=48000; N=4096; H=1024
x,_=librosa.load('/tmp/k04/k04.wav',sr=sr,mono=False)
v=librosa.load('/tmp/k04/sep/voc.wav',sr=sr,mono=False)[0]; i=librosa.load('/tmp/k04/sep/inst.wav',sr=sr,mono=False)[0]
L=x.shape[1]; pad=lambda a:np.pad(a[:,:L],((0,0),(0,max(0,L-a.shape[1]))))
v,i=pad(v),pad(i)
S=lambda a:stft(a,sr,nperseg=N,noverlap=N-H,boundary='even' if False else 'zeros')[2]
f,t,_=stft(x[0],sr,nperseg=N,noverlap=N-H)
X=np.stack([S(x[0]),S(x[1])]); mid=np.abs((X[0]+X[1])/2)
P=20*np.log10(mid+1e-9); base=median_filter(P,size=(31,1)); prom=P-base   # 31 bins ~ 360Hz
# candidate bins: harmonics 3..15 of 880.4 Hz, +-1 bin
cand=np.zeros(len(f),bool)
for n in range(3,16):
  k=int(round(880.4*n/(sr/N))); cand[max(0,k-1):k+2]=True
excess=np.where(cand[:,None],prom-6.0,0.0)           # keep up to +6 dB above local floor
hit=(prom>12)&cand[:,None]
# sustained: hit lasting >= 5 frames (~107 ms) -> steady tone, not vibrato voice
sus=uniform_filter1d(hit.astype(float),5,axis=1)>=0.99
sus=maximum_filter1d(sus.astype(np.uint8),5,axis=1).astype(bool)
red=np.clip(excess,0,12)*sus                         # max 12 dB cut
red=uniform_filter1d(red,3,axis=1)                    # smooth in time
G=10**(-red/20)
B=X*G[None]
_,b0=istft(B[0],sr,nperseg=N,noverlap=N-H); _,b1=istft(B[1],sr,nperseg=N,noverlap=N-H)
b=np.stack([b0,b1])[:,:L]
# C: subtractive remix in STFT domain
V=np.stack([S(v[0]),S(v[1])]); I=np.stack([S(i[0]),S(i[1])])
lf=np.log2(np.maximum(f,1)/2000.0)
Gi=10**((-2.5*np.exp(-0.5*(lf/0.7)**2))/20)           # inst bell -2.5 dB @2 kHz, ~1-4 kHz
Gv=10**((1.5*np.exp(-0.5*(np.log2(np.maximum(f,1)/3200.0)/0.5)**2))/20)  # vocal presence +1.5 dB @3.2 kHz
C=B+(Gi[None,:,None]-1)*(I*G[None])+(Gv[None,:,None]-1)*(V*G[None])
_,c0=istft(C[0],sr,nperseg=N,noverlap=N-H); _,c1=istft(C[1],sr,nperseg=N,noverlap=N-H)
c=np.stack([c0,c1])[:,:L]
_,a0=istft(X[0],sr,nperseg=N,noverlap=N-H); recon=a0[:L]-x[0]
info=dict(recon_err_db=float(20*np.log10(np.std(recon)/np.std(x[0]))),
  frames_touched_pct=float((red.max(0)>0.5).mean()*100), mean_cut_db_when_active=float(red[red>0.5].mean()),
  B_minus_A_db=float(20*np.log10(np.std(b-x)/np.std(x))), C_minus_A_db=float(20*np.log10(np.std(c-x)/np.std(x))))
print(json.dumps(info,indent=1))
for n,a in [('A',x),('B',b),('C',c)]: sf.write(f'/tmp/k04/raw_{n}.wav',a.T,sr,subtype='FLOAT')
