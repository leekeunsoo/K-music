"""곡 목록(JSON)을 ACE Music v1 Flash 서비스에 차례로 보내고 FLAC과 설정, 악보를 저장한다.

사용: python3 generate.py jobs/곡목록.json 출력폴더   (acemusic service start 뒤에 실행)
"""
import json,time,urllib.request,os,sys,traceback
A='http://127.0.0.1:23765';JOBS,O=sys.argv[1],sys.argv[2].rstrip('/')+'/'
def c(p,b=None):
    with urllib.request.urlopen(urllib.request.Request(A+p,data=None if b is None else json.dumps(b).encode()),timeout=120) as r:return json.load(r)
P=lambda *a:print('GEN',*a,flush=True)
os.makedirs(O,exist_ok=True)
for j in json.load(open(JOBS)):
    t=time.time();n=j.pop('name')
    if os.path.exists(O+n+'.flac'):P('SKIP',n);continue
    try:
        i=c('/api/sessions',j)['id'];ev=[];seq=0
        while True:
            e=c(f'/api/sessions/{i}/events?since={seq}')
            for x in e['events']:
                seq=x['seq']
                if x['event'] in('metadata','abc_final','error','warning','stage_end','status'):ev.append(x)
            if not e['events'] and e['status'] in('complete','stopped','failed'):break
            if time.time()-t>400:raise RuntimeError('timeout')
            time.sleep(1)
        st=e['status'];ab=None
        if st=='complete' and (j.get('abc') or j.get('score')):ab=c(f'/api/sessions/{i}/score',{})['abc']
        json.dump(dict(id=i,status=st,job=j,score=ab,events=ev),open(O+n+'.json','w'),ensure_ascii=False)
        if st!='complete':P('BAD',n,st,str(ev[-2:])[:400]);continue
        with urllib.request.urlopen(f'{A}/api/sessions/{i}/flac',timeout=120) as r:open(O+n+'.tmp','wb').write(r.read())
        os.rename(O+n+'.tmp',O+n+'.flac');P('OK',n,round(time.time()-t,1))
    except Exception as x:traceback.print_exc();P('ERR',n,x)
