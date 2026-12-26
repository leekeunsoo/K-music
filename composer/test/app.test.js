// Suno와 Claude를 흉내 낸 환경에서 프로그램 전체 흐름을 확인한다. 실행: node composer/test/app.test.js
// 입력 규칙은 실제 Suno 커넥터의 스키마, 답 모양은 조회 도구가 실제로 준 답(2026-12-26 확인)을 옮겼다.
// 노래 만들기의 답(clip_ids)은 도구 설명을 따랐고, 실제로 2곡이 보관함에 들어온 것을 확인했다.
const {chromium,devices}=require('playwright'),assert=require('assert'),path=require('path');
const shots=process.env.SHOTS;
const mock=opt=>{
 const str=max=>({type:'string',max}),opts={duration:{type:'number'},duration_strict:{type:'boolean'},title:str(256),lyrics:str(5000),style:str(1000),negative_style:str(1000),model:str(20),controls:{type:'object'},idempotency_key:str(255)};
 const SCH={'account-usage':{},'audio-create':{...opts,vocal_gender:str(6),description:str(3000)},'audio-covers-create':{...opts,id:str(99)},'audio-wait':{id:str(99),ids:{type:'object'},until:str(9)},'audio-download':{id:str(99),format:str(3),confirm:{type:'boolean'}},'library-list':{limit:{type:'number'},cursor:str(999)},'audio-retrieve':{id:str(99)}};
 const T=window.T={calls:[],docs:{},waits:0};const wrap=p=>({content:[{type:'text',text:JSON.stringify(p)}],payload:p});
 const mcp={listTools:async()=>({servers:opt.none?[]:[{server:'Suno',authStatus:'connected',tools:[]}]}),
  describeTool:async(s,t)=>{if(opt.nodesc)throw{code:'approval_required'};return({inputSchema:{properties:SCH[t]}})},
  callTool:async(s,t,i)=>{T.calls.push([t,JSON.parse(JSON.stringify(i))]);
   if(opt.none)throw{code:'server_not_connected',message:''};
   if(!SCH[t])throw{code:'not_in_manifest'};
   for(const k in i){const r=SCH[t][k];if(!r||typeof i[k]!==r.type||(r.max&&i[k].length>r.max))throw{code:'tool_error',message:'bad '+k}}
   if(/create/.test(t)&&!i.idempotency_key)throw{code:'tool_error',message:'no key'};
   if(opt.flaky&&t==='audio-create'&&!T.f){T.f=1;throw{code:'server_unavailable',retryable:true}}
   if(opt.nocontrols&&(i.controls||i.negative_style||i.vocal_gender))throw{code:'tool_error',message:'403 advanced controls'};
   const clip=(id,x={})=>({id,status:'complete',error:null,title:'곡',song_url:'https://suno.com/song/'+id,created_at:'2026-12-26T10:55:35.461Z',metadata:{duration:172.4,type:'generate',controls:{variety:0}},...x});
   const W=()=>{const l=i.ids.map((id,n)=>n&&!T.waits?{id,error:'temporarily unavailable'}:clip(id));T.waits++;return{...l[0],clips:l}};
   return wrap({'account-usage':()=>({allowed_models:['v6','v6.1'],features:['generate.cover'],metered_features:{},suno_account:{cancel_on:null,credits_remaining:2490,download_credits_remaining:opt.nodown?0:7,monthly_limit:2500,monthly_usage:10}}),
    'audio-create':()=>({id:'a1',status:'queued',clip_ids:['a1','a2']}),'audio-covers-create':()=>({id:'c1',status:'queued',clip_ids:['c1','c2']}),'audio-wait':W,
    'library-list':()=>i.cursor?{items:[clip('L3',{title:'다음 쪽 곡'})],next_cursor:null}:{items:[clip('L1',{title:'올린 음원 <img src=x onerror=window.X=1>.mp3'}),clip('L2',{title:'아직 만드는 곡',status:'streaming'})],next_cursor:'n1'},
    'audio-retrieve':()=>clip('L1',{metadata:{duration:172.4,lyrics:'[Chorus]\n가사'}}),
    'audio-download':()=>i.confirm?{status:'ready',format:i.format,url:'https://cdn1.suno.ai/a1.mp3'}:{status:'requires_credit',format:i.format,credits_remaining:opt.nodown?0:7,message:'uses a credit'}}[t]())}};
 const V=n=>`[Verse ${n}]\n마루 끝에 햇살 들면\n어머니가 떠오르네\n마른 손을 잡아 주던\n그날처럼 따뜻하네`,C='[Chorus]\n봄이 오면 봄이 오면\n그대에게 가리라\n힘겨웠던 그 하루도\n버릴 것이 없어라';
 const FULL=[V(1),C,'[Instrumental Break]',V(2),C,C.replace('Chorus','Bridge'),C.replace('Chorus','Final Chorus'),'[Outro]'].join('\n\n');
 const sample={json:async p=>{T.prompt=p;const m=p.match(/자료\(JSON\): (.*)/),d=JSON.parse(m[1]);
  return{title:'마루 끝의 봄',lyrics:p.includes('완곡 가사로 늘린다')?(opt.rewrites?FULL:'[Verse 1]\n'+d.가사.replace(/\[.*\]\n/g,'')+'\n\n'+FULL.slice(FULL.indexOf('[Chorus]'))):FULL}}};
 let cb;const fire=()=>cb&&cb({docs:Object.entries(T.docs).map(([id,d])=>({id,data:()=>d}))});
 const db={collection:()=>({onSnapshot:f=>{cb=f;setTimeout(fire)}}),doc:p=>{const id=p.split('/')[1];return{set:async d=>{T.docs[id]=d;fire()},delete:async()=>{delete T.docs[id];fire()}}}};
 window.claude={use:async n=>({mcp,sample,db})[n]||null};
};
(async()=>{
 const b=await chromium.launch(),url='file://'+path.join(__dirname,'../index.html');
 const open=async(o={},ctx={...devices['Galaxy S9+']})=>{const c=await b.newContext(ctx),p=await c.newPage();p.errs=[];p.on('pageerror',e=>p.errs.push(e.message));await p.addInitScript(mock,o);await p.goto(url,{waitUntil:'domcontentloaded'});await p.waitForTimeout(400);return p};
 const calls=(p,t)=>p.evaluate(t=>window.T.calls.filter(c=>c[0]===t).map(c=>c[1]),t);
 const shot=(p,n)=>shots&&p.screenshot({path:`${shots}/${n}.png`,fullPage:true});
 const wide=async p=>assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'가로로 넘침');

 // 1. 이야기 → 가사 → 확인 → 노래 2곡 → 합격 → 받기
 let p=await open();await shot(p,'1-start');await wide(p);
 await p.fill('#story','어머니를 그리는 노래');await p.click('#write');await p.waitForFunction(()=>title.value==='마루 끝의 봄');
 await p.click('#make');await p.waitForSelector('#confirm:not([hidden])');
 assert((await p.textContent('#cfText')).includes('2490'));assert.equal((await calls(p,'audio-create')).length,0,'확인 전에 만들면 안 됨');
 await shot(p,'2-confirm');await p.dblclick('#cfYes').catch(()=>{});await p.waitForFunction(()=>document.querySelectorAll('.take a').length===2,null,{timeout:15000});
 let c=await calls(p,'audio-create');assert.equal(c.length,1);assert.match(c[0].style,/82 BPM, D minor, solo male/);assert.match(c[0].negative_style,/female vocal/);assert.equal(c[0].vocal_gender,'male');assert.equal(c[0].model,'v6.1');assert(c[0].duration>=180&&c[0].duration<=300&&c[0].duration_strict===false,'완곡 길이를 목표로 보냄');
 assert.equal(await p.locator('text=Suno에서 듣기').count(),2,'잠깐 못 읽은 곡도 다시 물어 두 곡 모두 나와야 함');assert(await p.isVisible('text=2분 52초'));
 assert.equal(await p.getAttribute('.take a','href'),'https://suno.com/song/a1');
 await p.click('.take >> text=/^합격$/');await p.click('text=MP3 받기');await p.waitForSelector('text=쓰고 받기');
 assert((await calls(p,'audio-download')).every(x=>x.confirm===false),'횟수는 동의 뒤에만 씀');
 await p.click('text=쓰고 받기');await p.waitForSelector('text=MP3 파일 열기');await shot(p,'3-song');await wide(p);
 const doc=await p.evaluate(()=>Object.values(T.docs)[0]);assert.equal(doc.takes[0].v,'pass');assert.equal(doc.state,'done');
 // 임시 저장
 await p.reload();await p.waitForTimeout(300);assert.equal(await p.inputValue('#title'),'마루 끝의 봄');assert.deepEqual(p.errs,[]);

 // 2. 커버: 남의 글자가 화면 코드로 실행되지 않고, 고급 설정이 막히면 기본 설정으로 다시
 p=await open({nocontrols:1});await p.check('#genre-blues');await p.check('#voice-f1');await p.click('#pick');await p.waitForSelector('text=이 곡으로');assert(!await p.isVisible('text=아직 만드는 곡'));await p.click('text=더 보기');await p.waitForSelector('text=다음 쪽 곡');assert(await p.isHidden('text=더 보기'));await shot(p,'5-pick');await wide(p);await p.click('text=이 곡으로');await p.click('#shNo');await p.click('#cfYes');
 await p.click('text=기본 설정으로 다시');await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기',{timeout:15000});
 c=await calls(p,'audio-covers-create');assert.equal(c.length,2);assert.equal(c[0].controls.audio_influence,.8);assert(!c[1].controls&&!c[1].negative_style);assert(!('vocal_gender'in c[0]));assert.equal(c[0].controls.variety,0);assert.equal(c[1].id,'L1');assert(c[1].lyrics,'가사가 없으면 연주곡이 됨');assert.match(c[1].style,/blues trot, .*72 BPM, A minor, solo female/);
 assert.equal(await p.evaluate(()=>window.X),undefined);assert.deepEqual(p.errs,[]);

 // 3. 답이 끊기면 저절로 다시 보내지 않고, 눌렀을 때 같은 주문 번호로 확인
 p=await open({flaky:1});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('button:text-is("다시 확인")');
 assert.equal((await calls(p,'audio-create')).length,1);await p.click('button:text-is("다시 확인")');await p.waitForSelector('text=Suno에서 듣기');
 c=await calls(p,'audio-create');assert.equal(c.length,2);assert.equal(c[0].idempotency_key,c[1].idempotency_key);

 // 하루가 지난 주문은 다시 보내지 않는다. 24시간 뒤에는 같은 번호라도 새로 만들어진다
 p=await open({flaky:1});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('button:text-is("다시 확인")');
 await p.evaluate(()=>{const n=Date.now;Date.now=()=>n()+24*36e5});await p.click('button:text-is("다시 확인")');await p.waitForTimeout(200);assert.equal((await calls(p,'audio-create')).length,1);

 // 새 노래도 고급 설정이 막히면 기본 설정으로 다시
 p=await open({nocontrols:1});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');await p.click('#shNo');await p.click('#cfYes');await p.click('text=기본 설정으로 다시');await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기',{timeout:15000});
 c=await calls(p,'audio-create');assert(!c[1].vocal_gender&&!c[1].negative_style&&c[1].style);

 // 도구 설명을 못 읽어도 커버에 없는 값을 보내지 않고, 다운로드 횟수가 0이면 쓰자고 묻지 않는다
 p=await open({nodesc:1,nodown:1});await p.click('#pick');await p.click('text=이 곡으로');await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기',{timeout:15000});assert.equal((await calls(p,'audio-covers-create')).length,1);
 await p.click('.take >> text=/^합격$/');await p.click('text=MP3 받기');await p.waitForSelector('text=다운로드 횟수를 다 썼어요');assert(!await p.isVisible('text=쓰고 받기'));assert.deepEqual(p.errs,[]);

 // 짧은 가사: 적은 줄을 그대로 두고 완곡으로 늘린 뒤에 확인을 받는다
 const mine='눈감으면 여행이 시작되고\n눈을 뜨면 텅빈 방안에 덩그라니\n스르르 또다른 세상을 향해 눈을 감는다';
 p=await open();await p.fill('#title','내 제목');await p.fill('#lyrics',mine);await p.click('#make');await p.waitForSelector('#short:not([hidden])');assert(await p.isHidden('#confirm'));await shot(p,'6-short');await wide(p);
 await p.click('#shYes');await p.waitForSelector('#confirm:not([hidden])');await shot(p,'7-grown');
 const grown=await p.inputValue('#lyrics');assert(mine.split('\n').every(l=>grown.includes(l)));assert.equal(await p.inputValue('#title'),'내 제목');assert.equal((await calls(p,'audio-create')).length,0);
 await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기',{timeout:15000});c=await calls(p,'audio-create');assert.equal(c[0].lyrics,grown);assert(c[0].duration>=180);assert.deepEqual(p.errs,[]);
 // 적은 줄이 바뀐 가사는 쓰지 않는다. 짧게 만들기를 고르면 길이를 늘려 달라고 하지 않는다
 p=await open({rewrites:1});await p.fill('#lyrics',mine);await p.click('#make');await p.click('#shYes');await p.waitForFunction(()=>lyErr.textContent.includes('쓰지 않았어요'));assert.equal(await p.inputValue('#lyrics'),mine);
 await p.click('#shNo');await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기',{timeout:15000});assert(!('duration'in(await calls(p,'audio-create'))[0]));

 // 4. 연결 전: 안내가 열리고 아무것도 만들지 않음. 넓은 화면, 어두운 화면
 p=await open({none:1},{viewport:{width:1200,height:900},colorScheme:'dark'});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');await p.click('#shNo');
 await p.waitForFunction(()=>mkErr.textContent.includes('연결되지'));assert(await p.evaluate(()=>guide.open));assert.equal((await calls(p,'audio-create')).length,0);await shot(p,'4-dark');await wide(p);
 await b.close();console.log('모두 통과');
})().catch(e=>{console.error(e);process.exit(1)});
