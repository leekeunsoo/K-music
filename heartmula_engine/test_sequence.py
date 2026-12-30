import sys,torch,copy;sys.path[:0]=[sys.argv[1]+'/src',__import__('os').path.dirname(__import__('os').path.abspath(__file__))]
import types,importlib.util
for n in('heartlib','heartlib.heartmula'):
    k=types.ModuleType(n);k.__path__=[sys.argv[1]+'/src/'+n.replace('.','/')];sys.modules[n]=k
import heartlib.heartmula.modeling_heartmula as M
from torchtune.models import llama3_2
from heartlib.heartmula.configuration_heartmula import HeartMuLaConfig
t=lambda n:lambda:llama3_2.llama3_2(vocab_size=128,num_layers=n,num_heads=4,num_kv_heads=2,embed_dim=64,max_seq_len=256,intermediate_dim=128,scale_factor=32)
M.FLAVORS.update({'llama-3B':t(2),'llama-300M':t(2)})
torch.manual_seed(0);m=M.HeartMuLa(HeartMuLaConfig(text_vocab_size=128300,audio_vocab_size=8197));
for p in m.parameters():
    if p.dim()>1: torch.nn.init.normal_(p,std=.05)
from sequence import losses,prefix_embed
from train_lora import attach,lora_state,merge
tag=[1,5,6,2];ly=[1,9,8,7,2];fr=torch.randint(0,8192,(12,8))
# 기준: 원래 생성 코드의 캐시 경로로 각 프레임 확률을 계산
g=copy.deepcopy(m);g.setup_caches(1);cap=[]
import torch.nn.functional as F
def fake(l,k,temp):
    i=len(cap);cap.append(l.clone());T=i//8;return fr[T,i%8].view(1,1).int()
M.sample_topk=fake
P=len(tag)+1+len(ly);tk=torch.zeros(1,P,9,dtype=torch.long);tk[0,:len(tag),-1]=torch.tensor(tag);tk[0,len(tag)+1:,-1]=torch.tensor(ly);mk=torch.zeros_like(tk,dtype=torch.bool);mk[...,-1]=True
with torch.no_grad():
    for i in range(12):
        if i==0:g.generate_frame(tk,mk,torch.arange(P)[None],1.,50,1.,continuous_segments=torch.zeros(1,512),starts=[len(tag)])
        else:
            z=torch.zeros(1,1,9,dtype=torch.long);z[0,0,:8]=fr[i-1];w=torch.ones_like(z,dtype=torch.bool);w[...,-1]=False
            g.generate_frame(z,w,torch.tensor([[P+i-1]]),1.,50,1.)
ce=[float(F.cross_entropy(cap[i],fr[i//8,i%8].view(1))) for i in range(96)]
a=sum(ce[i] for i in range(0,96,8))/12;b=sum(ce[i] for i in range(96) if i%8)/84
x,y=losses(m,tag,ly,fr,ended=False);print('생성코드',a,b,'학습코드',float(x),float(y));assert abs(a-x)<1e-3 and abs(b-y)<1e-3
ps=attach(m);print('params',len(ps));o=torch.optim.AdamW(ps,lr=3e-3)
for i in range(60):
    x,y=losses(m,tag,ly,fr,checkpoint=True);(x+y).backward();o.step();o.zero_grad()
    if i%20==0:print(i,float(x+y))
e=losses(m,tag,ly,fr,ended=False);torch.save(lora_state(m),'/tmp/hm_test_lora.pt')
n=copy.deepcopy(g);n.reset_caches()
torch.manual_seed(0);n=M.HeartMuLa(m.config);sd={k.replace('.base.','.'):v for k,v in m.state_dict().items() if not k.endswith(('.A','.B'))};print(n.load_state_dict(sd,strict=False))
merge(n,'/tmp/hm_test_lora.pt');f=losses(n,tag,ly,fr,ended=False);print('학습후',[float(v) for v in e],'합친뒤',[float(v) for v in f]);assert abs(float(e[0]-f[0]))<1e-3
u=losses(n,tag,ly,fr,uncond=True);print('uncond ok')
from generate_batch import sing
import importlib;M.sample_topk=lambda l,k,t:torch.multinomial(torch.softmax(l/t,-1),1).int()
n.max_seq_len=256;r=sing(n,tag,ly,3,max_frames=30);print([(tuple(a.shape),b) for a,b in r])
hit=[0]
def s2(l,k,t):
    hit[0]+=1;v=torch.full((l.shape[0],1),7)
    if hit[0]==8*5+1:v[1]=8193
    if hit[0]>8*9:v[:]=8193
    return v.int()
M.sample_topk=s2;r=sing(n,tag,ly,3,max_frames=60);print([(tuple(a.shape),b) for a,b in r]);assert [a.shape[0] for a,_ in r]==[9,5,9]
