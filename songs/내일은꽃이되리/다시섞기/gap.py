import sys,numpy as np,soundfile as S,librosa
from scipy.signal import butter,sosfiltfilt
n,bpm=sys.argv[1],float(sys.argv[2]);a,b=float(sys.argv[3]),float(sys.argv[4]) # 구간(초)
D=f'/root/run/st/htdemucs/{n}/';X={k:S.read(D+k+'.wav',always_2d=True) for k in('vocals','drums','bass','other')};r=X['vocals'][1];X={k:v[0][int(a*r):int(b*r)] for k,v in X.items()}
v=X['vocals'];I=X['drums']+X['bass']+X['other'];db=lambda x:10*np.log10((x**2).mean()+1e-12)
h=int(.01*r);env=lambda x:10*np.log10((x[:len(x)//h*h].reshape(-1,h*2)**2).mean(1)+1e-10)
e=env(v);ei=env(I);on=e>np.percentile(e,95)-14
print('==',n,'부를 때 목소리-반주 %.1f dB'%(np.mean(e[on])-np.mean(ei[on])))
for lo,hi in((80,250),(250,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,14000)):
    s=butter(4,[lo,hi],'band',fs=r,output='sos');x,y=env(sosfiltfilt(s,v,axis=0)),env(sosfiltfilt(s,I,axis=0));print('  %5d~%5d 목소리-반주 %.1f'%(lo,hi,x[on].mean()-y[on].mean()),end='')
print()
m,s=(v@[.5,.5]),(v@[.5,-.5]);print('목소리 좌우폭 %.3f 반주 %.3f'%(np.sqrt((s**2).mean()/(m**2).mean()),np.sqrt(((I@[.5,-.5])**2).mean()/((I@[.5,.5])**2).mean())))
# 꼬리 울림: 크게 부르다 멈춘 뒤 150~400ms 크기
t=[];i=20
while i<len(e)-45:
    if e[i-10:i].mean()>np.percentile(e,70) and e[i+3]<e[i-10:i].mean()-10 and (e[i+3:i+45]<e[i-10:i].mean()-6).all():
        ref=e[i-10:i].mean();t.append([e[i+10]-ref,e[i+20]-ref,e[i+40]-ref]);i+=40
    i+=1
print('끊긴 곳',len(t),'0.1/0.2/0.4초 뒤 dB',np.round(np.median(t,0),1) if t else '')
# 박자: 목소리 음절 시작과 드럼 격자
o=librosa.onset.onset_detect(y=X['drums'].mean(1),sr=r,units='time',backtrack=False,hop_length=256);g=60/bpm/4
ph=lambda t:np.angle(np.exp(2j*np.pi*t/g).mean())/2/np.pi*g
vo=librosa.onset.onset_detect(y=v.mean(1),sr=r,units='time',hop_length=256);p=ph(o)
f=lambda t:((t-p+g/2)%g-g/2)*1000
print('드럼 흔들림 %.0fms, 목소리 치우침 %.0fms 흔들림 %.0fms'%(np.abs(f(o)).mean(),np.median(f(vo)),np.abs(f(vo)-np.median(f(vo))).mean()))
import pyloudnorm
