// Suno와 Claude를 흉내 낸 환경에서 프로그램 전체 흐름을 확인한다. 실행: node composer/test/app.test.js
// Suno 입력 규칙은 공개된 스키마(2026-12 확인)를 옮긴 것으로, 규칙에 없는 값이 가면 실패한다.
const {chromium,devices}=require('playwright'),assert=require('assert'),path=require('path');
const shots=process.env.SHOTS;
const mock=opt=>{
 const str=max=>({type:'string',max}),opts={title:str(256),lyrics:str(5000),style:str(1000),negative_style:str(1000),vocal_gender:str(6),controls:{type:'object'},idempotency_key:str(255)};
 const SCH={'account-usage':{},'audio-create':{...opts,description:str(3000)},'audio-covers-create':{...opts,id:str(99)},'audio-wait':{id:str(99),ids:{type:'object'},until:str(9)},'audio-download':{id:str(99),format:str(3),confirm:{type:'boolean'}},'library-list':{},'audio-retrieve':{id:str(99)}};
 const T=window.T={calls:[],docs:{},waits:0};const wrap=p=>({content:[{type:'text',text:JSON.stringify(p)}],payload:p});
 const mcp={listTools:async()=>({servers:opt.none?[]:[{server:'Suno',authStatus:'connected',tools:[]}]}),
  describeTool:async(s,t)=>({inputSchema:{properties:SCH[t]}}),
  callTool:async(s,t,i)=>{T.calls.push([t,JSON.parse(JSON.stringify(i))]);
   if(opt.none)throw{code:'server_not_connected',message:''};
   if(!SCH[t])throw{code:'not_in_manifest'};
   for(const k in i){const r=SCH[t][k];if(!r||typeof i[k]!==r.type||(r.max&&i[k].length>r.max))throw{code:'tool_error',message:'bad '+k}}
   if(/create/.test(t)&&!i.idempotency_key)throw{code:'tool_error',message:'no key'};
   if(opt.flaky&&t==='audio-create'&&!T.f){T.f=1;throw{code:'server_unavailable',retryable:true}}
   if(opt.nocontrols&&i.controls)throw{code:'tool_error',message:'403 advanced controls'};
   return wrap({'account-usage':{credits_remaining:2490},'audio-create':{clips:[{id:'a1',status:'submitted'},{id:'a2',status:'submitted'}]},'audio-covers-create':{clips:[{id:'c1',status:'queued'},{id:'c2',status:'queued'}]},
    'audio-wait':{clips:(i.ids||[]).map(id=>({id,status:'complete',duration:172}))},'library-list':{clips:[{id:'L1',title:'올린 음원 <img src=x onerror=window.X=1>'}]},
    'audio-retrieve':{id:'L1',lyrics:'[Chorus]\n가사'},'audio-download':i.confirm?{status:'ready',download_url:'https://cdn1.suno.ai/a1.mp3'}:{status:'requires_credit'}}[t])}};
 const sample={json:async p=>{T.prompt=p;return{title:'마루 끝의 봄',lyrics:'[Verse 1]\n마루 끝에 햇살 들면\n어머니가 떠오르네\n마른 손을 잡아 주던\n그날처럼 따뜻하네\n\n[Chorus]\n봄이 오면 봄이 오면\n그대에게 가리라\n힘겨웠던 그 하루도\n버릴 것이 없어라'}}};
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
 await shot(p,'2-confirm');await p.dblclick('#cfYes').catch(()=>{});await p.waitForSelector('text=Suno에서 듣기');
 let c=await calls(p,'audio-create');assert.equal(c.length,1);assert.match(c[0].style,/82 BPM, D minor, solo male/);assert.match(c[0].negative_style,/female vocal/);assert.equal(c[0].vocal_gender,'male');
 assert.equal(await p.getAttribute('.take a','href'),'https://suno.com/song/a1');
 await p.click('.take >> text=/^합격$/');await p.click('text=MP3 받기');await p.waitForSelector('text=쓰고 받기');
 assert((await calls(p,'audio-download')).every(x=>x.confirm===false),'횟수는 동의 뒤에만 씀');
 await p.click('text=쓰고 받기');await p.waitForSelector('text=MP3 파일 열기');await shot(p,'3-song');await wide(p);
 const doc=await p.evaluate(()=>Object.values(T.docs)[0]);assert.equal(doc.takes[0].v,'pass');assert.equal(doc.state,'done');
 // 임시 저장
 await p.reload();await p.waitForTimeout(300);assert.equal(await p.inputValue('#title'),'마루 끝의 봄');assert.deepEqual(p.errs,[]);

 // 2. 커버: 남의 글자가 화면 코드로 실행되지 않고, 고급 설정이 막히면 기본 설정으로 다시
 p=await open({nocontrols:1});await p.check('#genre-blues');await p.check('#voice-f1');await p.click('#pick');await p.click('text=이 곡으로');await p.click('#cfYes');
 await p.click('text=기본 설정으로 다시');await p.click('#cfYes');await p.waitForSelector('text=Suno에서 듣기');
 c=await calls(p,'audio-covers-create');assert.equal(c.length,2);assert.equal(c[0].controls.audio_influence,.8);assert(!c[1].controls);assert.equal(c[1].id,'L1');assert(c[1].lyrics,'가사가 없으면 연주곡이 됨');assert.match(c[1].style,/blues trot, .*72 BPM, A minor, solo female/);
 assert.equal(await p.evaluate(()=>window.X),undefined);assert.deepEqual(p.errs,[]);

 // 3. 답이 끊기면 저절로 다시 보내지 않고, 눌렀을 때 같은 주문 번호로 확인
 p=await open({flaky:1});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');await p.click('#cfYes');await p.waitForSelector('button:text-is("다시 확인")');
 assert.equal((await calls(p,'audio-create')).length,1);await p.click('button:text-is("다시 확인")');await p.waitForSelector('text=Suno에서 듣기');
 c=await calls(p,'audio-create');assert.equal(c.length,2);assert.equal(c[0].idempotency_key,c[1].idempotency_key);

 // 4. 연결 전: 안내가 열리고 아무것도 만들지 않음. 넓은 화면, 어두운 화면
 p=await open({none:1},{viewport:{width:1200,height:900},colorScheme:'dark'});await p.fill('#lyrics','[Chorus]\n봄이 오면');await p.click('#make');
 await p.waitForFunction(()=>mkErr.textContent.includes('연결되지'));assert(await p.evaluate(()=>guide.open));assert.equal((await calls(p,'audio-create')).length,0);await shot(p,'4-dark');await wide(p);
 await b.close();console.log('모두 통과');
})().catch(e=>{console.error(e);process.exit(1)});
