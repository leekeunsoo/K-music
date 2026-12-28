import torch,time,json,sys,traceback,soundfile as sf,numpy as np
import torchaudio
def save(p,w,sr,**k):sf.write(p+'.tmp',w.numpy().T,sr,format='FLAC',subtype='PCM_16');import os;os.rename(p+'.tmp',p)
torchaudio.save=save
from heartlib import HeartMuLaGenPipeline
P=lambda *a:print('GEN',*a,flush=True);O='/root/o/';t=time.time()
d=torch.device('cuda');pipe=HeartMuLaGenPipeline.from_pretrained('/root/ckpt',device={'mula':d,'codec':d},dtype={'mula':torch.bfloat16,'codec':torch.float32},version='3B',lazy_load=False);P('LOADED',round(time.time()-t))
import heartlib.pipelines.music_generation as mg
mg.tqdm=lambda x,**k:x
for q in json.load(open('/root/jobs.json')):
    t=time.time()
    try:
        torch.manual_seed(q['seed']);torch.cuda.manual_seed_all(q['seed'])
        with torch.no_grad():pipe({'lyrics':q['lyrics'],'tags':q['tags']},max_audio_length_ms=q['ms'],save_path=O+q['name']+'.flac',topk=50,temperature=q['temp'],cfg_scale=q['cfg'])
        json.dump(q,open(O+q['name']+'.json','w'),ensure_ascii=False);P('OK',q['name'],round(time.time()-t))
    except Exception as x:traceback.print_exc();P('ERR',q['name'],x)
