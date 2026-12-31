import sys;sys.path.insert(0,'/root/run/band/band_engine')
import numpy as np,soundfile as S,librosa,pyloudnorm as L,json
from scipy.signal import butter,sosfilt,sosfiltfilt,fftconvolve,resample_poly
from scipy.ndimage import gaussian_filter1d
from kband.mix import biquad,compress,limit,reverb_ir,envelope
n,out=sys.argv[1],sys.argv[2];NEW=float(sys.argv[3]) if len(sys.argv)>3 else 0;SR=48000;db=lambda g:10**(g/20)
import glob
src=glob.glob(f'/root/run/a/{n}.flac')[0];x,r=S.read(src);assert r==SR;N=len(x)
def st(k):
    y,q=S.read(f'/root/run/st/htdemucs/{n}/{k}.wav');y=y if q==SR else resample_poly(y,160,147,axis=0);y=y[:N];return np.pad(y,((0,N-len(y)),(0,0)))
v,d,b,o=map(st,('vocals','drums','bass','other'));res=x-(v+d+b+o)
eq=lambda y,q:sosfilt(np.array([biquad(*a) for a in q]),y,axis=0)
# 첫 박 위치
e=librosa.onset.onset_strength(y=d.mean(1).astype('f4'),sr=SR,hop_length=128);T=np.arange(len(e))*128/SR;g=60/92/2
off=np.angle((e**2*np.exp(2j*np.pi*T/g)).sum())/2/np.pi*g
# librosa 치우침 보정: 같은 계산을 알고 있는 딱 소리에 해 본다
z=np.zeros(SR*20,'f4')
for i in range(30):z[int(i*g*2*SR)+100:][:400]+=np.random.default_rng(i).standard_normal(400)*np.exp(-np.arange(400)/80)
ez=librosa.onset.onset_strength(y=z,sr=SR,hop_length=128);Tz=np.arange(len(ez))*128/SR;lag=np.angle((ez**2*np.exp(2j*np.pi*Tz/(2*g))).sum())/2/np.pi*2*g-100/SR
off-=lag;print(n,'첫 박 %.0fms (측정 늦음 %.0fms)'%(off*1000,lag*1000))
E=lambda y,w=4800:10*np.log10(np.convolve((y**2).mean(1),np.ones(w)/w,'same')[::480]+1e-9)
# 노래: 합격곡보다 두꺼운 낮은 쪽을 덜고 가운데를 살린다. 소절끼리 세고 여린 차이를 넓힌다
ev=E(v);on=ev>np.percentile(ev,95)-22;c=gaussian_filter1d(np.where(on,10**(ev/10),0),120)/np.maximum(gaussian_filter1d(on*1.,120),1e-3)
c=10*np.log10(c+1e-9);med=np.median(c[on]);ride=np.clip((c-med)*.9,-3,2.2);ride=gaussian_filter1d(np.where(gaussian_filter1d(on*1.,120)>.03,ride,0),60)
v2=eq(v,[("pk",170,-2.5,.8),("pk",380,-2,.9),("pk",1300,2,.8)])*db(np.interp(np.arange(N),np.arange(len(ride))*480,ride))[:,None]
# 덧반주
B={}
for f in glob.glob('/root/run/bandout/*.dry.npy'):
    y=np.load(f).astype(float);s=int(round((off-(.012 if 'strum' in f else 0))*SR));y=np.roll(y,s,0);y=y[:N];B[f.split('/')[-1][:-8]]=np.pad(y,((0,N-len(y)),(0,0)))
add={'strumL':0,'strumR':0,'nylon':-2,'piano':-2,'violins':-1,'violins2':-1,'violas':0,'celli':-3}
away=np.clip(envelope(v2,40,350)/(np.percentile(envelope(v2,40,350),90)*.3),0,1)[:,None]
new=sum(y*db(add[k]) for k,y in B.items());strn=sum(B[k]*db(add[k]) for k in('violins','violins2','violas','celli'))
sec=[(0,.5),(4,.55),(12,.8),(17,1),(33,.8),(35,.7),(43,.85),(48,1),(56,.85),(60,.75),(69,1.05),(85,.9),(86,.85),(93,.5)]
bar=240/92;t=np.arange(N)/SR-off;lv=np.interp(t,[a*bar for a,_ in sec for _ in(0,1)][1:]+[1e3],[q for _,q in sec for _ in(0,1)][:-1]+[.5]) if 0 else np.array([q for _,q in sec])[np.clip(np.searchsorted([a*bar for a,_ in sec],t,'right')-1,0,None)]
lv=gaussian_filter1d(lv[::480],25);lv=np.interp(np.arange(N),np.arange(len(lv))*480,lv)[:,None]
new=eq(new,[('pk',340,-4,.7)]);strn=eq(strn,[('pk',340,-3,.7)]);band0=d+b+o;new*=lv;strn=strn*lv
k=np.sqrt((band0**2).mean()/(new**2).mean())*db(NEW-6);new*=k;strn*=k
side=lambda y,w:np.stack([y.mean(1)+w*(y[:,0]-y[:,1])/2,y.mean(1)-w*(y[:,0]-y[:,1])/2],1)
drums=eq(d,[("pk",3000,3,.7),("hs",6000,2.5,.7)]);bass=b*db(-2);oth=side(eq(o,[("pk",1500,1.5,.7)]),1.4 if n[:2]=="C2" else 1.0)*db(2.5)
band=drums+bass+oth+res+new*db(-1.5*away)
# 목소리와 반주를 같은 방에 둔다
ir=reverb_ir(1.9,.022,np.random.default_rng(3));wet=lambda y:np.stack([fftconvolve(y[:,i],ir[:,i])[:N] for i in(0,1)],1)
room=wet(v2*.13+(oth+new)*.10+drums*.05+strn*.12)
va,bb=E(v2),E(band);tb=np.arange(len(va))/100-off
# 구간마다: (시작 마디, 목소리-반주 목표 dB, 전체 세기 dB). 합격곡은 절 약 1, 후렴 5, 마지막 후렴 약 3이고 곡이 갈수록 커진다
PL=[(0,None,-4),(4,2.5,-4.5),(12,3.5,-3),(17,4.8,-1.2),(33,None,-2),(35,2.8,-3.5),(43,3.5,-2.2),(48,4.8,-.6),(56,None,-1.5),(60,3,-3),(69,4,0),(85,None,-1),(86,3,-2.5),(93,None,-2.5)]
G=np.zeros(len(va));M_=np.zeros(len(va));lastg=None;log=[]
for i,(s0,q,mm) in enumerate(PL):
    s1=PL[i+1][0] if i+1<len(PL) else 200;w=(tb>=s0*bar)&(tb<s1*bar) if i else tb<s1*bar
    if q is not None:
        m=w&(va>np.percentile(va[w],90)-14);gp=va[m].mean()-bb[m].mean();lastg=float(np.clip(gp-q,-5,6));log.append('%d:%.1f'%(s0,gp))
    G[w]=np.nan if lastg is None or q is None else lastg;M_[w]=mm
ok=~np.isnan(G);G=np.interp(np.arange(len(G)),np.flatnonzero(ok),G[ok])
up=lambda c,s:db(np.interp(np.arange(N),np.arange(len(c))*480,gaussian_filter1d(c,s)))[:,None]
print('구간별 목소리-반주(맞추기 전)',log);band=band*up(G,40)
y=(v2+band+room*db(.5))*up(M_,40)
y=sosfilt(butter(2,28,'high',fs=SR,output='sos'),y,axis=0);y=compress(y,1.35,30,200,5)
M=L.Meter(SR);tgt=min(M.integrated_loudness(x),-10.5);print('LUFS 원본 %.1f'%M.integrated_loudness(x))
for _ in range(2):y*=db(tgt-M.integrated_loudness(limit(y,-1.5)))
y=limit(y,-1.5);f=int(2*SR);y[-f:]*=np.linspace(1,0,f)[:,None]
S.write(out,y,SR,subtype='PCM_24');print('LUFS %.1f 최고 %.2f'%(M.integrated_loudness(y),np.abs(y).max()))
S.write(out.replace('.flac','_덧반주만.flac'),new+strn*0,SR)
# 섞기 검사: 분리 없이 알고 있는 조각으로 합격곡과 같은 표를 낸다
a0,b0=int(44.3*SR),int(86*SR);h=960;ee=lambda q:10*np.log10((q[:len(q)//h*h].reshape(-1,h*2)**2).mean(1)+1e-10)
V,I=(v2+wet(v2*.13))[a0:b0],(y*0+band)[a0:b0];w=ee(V)>np.percentile(ee(V),95)-14
for lo,hi in((80,250),(250,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,14000)):
    s=butter(4,[lo,hi],'band',fs=SR,output='sos');p=ee(sosfiltfilt(s,V,axis=0));q=ee(sosfiltfilt(s,I,axis=0));print('%d:%.1f'%(lo,p[w].mean()-q[w].mean()),end=' ')
print('| 폭 %.3f'%np.sqrt(((I@[.5,-.5])**2).mean()/((I@[.5,.5])**2).mean()))
