import numpy as np, librosa, soundfile as sf, pyloudnorm as pyln, json
from scipy.signal import stft, istft
from scipy.ndimage import uniform_filter1d, uniform_filter
sr=48000; N=2048; H=512
c,_=sf.read('/tmp/k04/out_C.wav'); c=c.T
v=librosa.load('/tmp/k04/sepC/out_C_(Vocals)_UVR-MDX-NET-Inst_HQ_3.wav',sr=sr,mono=False)[0]
L=c.shape[1]; v=np.pad(v[:,:L],((0,0),(0,max(0,L-v.shape[1]))))
S=lambda a:stft(a,sr,nperseg=N,noverlap=N-H)[2]
I=lambda Z:istft(Z,sr,nperseg=N,noverlap=N-H)[1][:L]
VL,VR=S(v[0]),S(v[1]); f=np.fft.rfftfreq(N,1/sr)
Pm=(np.abs(VL)**2+np.abs(VR)**2)/2
# recursive smoothing
Ps=np.empty_like(Pm); a=0.6; Ps[:,0]=Pm[:,0]
for k in range(1,Pm.shape[1]): Ps[:,k]=a*Ps[:,k-1]+(1-a)*Pm[:,k]
RT=3.8; Td=0.15; dt=H/sr; nd=int(round(Td/dt)); delta=3*np.log(10)/RT
def variant(beta,floor_db,side_db,name):
  late=np.zeros_like(Ps); late[:,nd:]=np.exp(-2*delta*Td)*Ps[:,:-nd]
  cur=np.empty_like(Pm); cur[:,0]=Pm[:,0]
  for k in range(1,Pm.shape[1]): cur[:,k]=0.3*cur[:,k-1]+0.7*Pm[:,k]
  r=late/np.maximum(cur,1e-12)
  w=np.clip((r-0.75)/(1.1-0.75),0,1)*beta          # 0 on fresh/sustained sound, 1 on pure decay
  G=10**(w*floor_db/20)
  G=uniform_filter(G,size=(3,3))
  band=((f>=150)&(f<=10000)).astype(float)[:,None]
  G=1-(1-G)*band                                   # only 120 Hz - 10 kHz
  dL=I((G-1)*VL); dR=I((G-1)*VR)
  sv=(v[0]-v[1])/2; Sv=S(sv); gs=10**(side_db/20)
  ds=I((gs-1)*Sv*band)
  out=np.stack([c[0]+dL+ds, c[1]+dR-ds])
  m=pyln.Meter(sr); l=m.integrated_loudness(out.T); out*=10**((-14-l)/20)
  sf.write(f'/tmp/k04/out_{name}.wav',out.T,sr,subtype='PCM_24')
  d=out-c; print(name, 'diff vs C', round(20*np.log10(np.std(d)/np.std(c)),1),'dB; peak', round(20*np.log10(np.abs(out).max()),2), 'dBFS; mean gain on vocal', round(float(20*np.log10(np.mean(G[band[:,0]>0]))),2),'dB')
variant(1.0,-6,-2,'CR1'); variant(1.0,-10,-4,'CR2')
