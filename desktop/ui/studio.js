'use strict'
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)]
const e=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const ic=n=>'<i data-lucide="'+n+'"></i>'
const btn=(cmd,title,icon='',cls='',id='')=>'<button class="'+cls+'" data-do="'+cmd+'" data-id="'+e(id)+'">'+(icon?ic(icon):'')+e(title)+'</button>'
const icons=()=>lucide.createIcons()
let api,S,cm,L,lab,mode='board',tab='study',filter='全部',dirty=false,rev=0,savedRev=0,saveTimer
let saving=Promise.resolve(),running=false,testing=false,zoom=16,notice,activity='all',day=localDay(),customKey=''
let lib={src:'',kind:'',q:'',related:false,entry:null,idx:null,top:0},requestId=0
const chats={},answers={},readScroll={},attempts={},openDocs={}
const groups={0:'环境准备',1:'双框架对照',10:'索引练习',13:'Triton 进阶',20:'TileLang 进阶',26:'模型算子',32:'FlashAttention',38:'TileLang 实战',46:'Triton 实战',50:'Triton 基础语法',62:'KDA · Kimi Delta',70:'NVlabs KDA 案例'}
const markdown=markdownit({html:false,linkify:false,typographer:false})
markdown.use(texmath,{engine:katex,delimiters:['dollars','brackets'],katexOptions:{throwOnError:false,trust:false,strict:'ignore',maxExpand:300,maxSize:16}})
let images={}
markdown.renderer.rules.image=(t,i)=>{
  const name=t[i].attrGet('src')
  return images[name]?'<img alt="示意图" src="data:image/png;base64,'+images[name]+'">':'<small>'+e(t[i].content||'插图见原文')+'</small>'
}
markdown.renderer.rules.fence=(tokens,i)=>'<pre><code class="'+(/^(python|py)\b/i.test(tokens[i].info)?'py':'')+'">'+e(tokens[i].content)+'</code></pre>'
function md(s,pics={}){images=pics;return markdown.render(s||'')}
function toast(s){clearTimeout(notice);$('#toast').textContent=s;$('#toast').hidden=false;notice=setTimeout(()=>$('#toast').hidden=true,3600)}
function idLabel(k){return /^\d+$/.test(k)?String(k).padStart(2,'0'):'✧'}
// Display order is independent of stable lesson IDs and saved progress.
function learningPath(){
  const a=S.lessons
  return [a[0], ...a.slice(50,62), ...a.slice(1,50), ...a.slice(62)]
}
function items(){
  return [...learningPath(),...Object.entries(S.custom).map(([id,c])=>({id,title:c.title,tech:'自定义',name:''})),...Object.values(openDocs)]
}
function nav(){
  const n=S.completed.filter(x=>/^\d+$/.test(x)).length
  $('#total').textContent=n+' / '+S.lessons.length
  $('#progress').style.width=(100*n/S.lessons.length)+'%'
  $('#filters').innerHTML=['全部','Triton','TileLang','自建'].map(x=>btn('filter',x,'',filter===x?'on':'',x)).join('')
  const q=$('#query').value.toLowerCase().trim()
  let html='',group='',old='',count=0
  for(const item of items()){
    const k=item.id
    if(groups[k])group=groups[k]
    if(!/^\d+$/.test(k))group=item.tech==='自定义'?'我的习题':'本地文件'
    if(filter!=='全部'&&(filter==='自建'?/^\d+$/.test(k):item.tech!==filter&&item.tech!=='双框架'))continue
    if(![item.title,item.name,idLabel(k),item.tech,group].join(' ').toLowerCase().includes(q))continue
    if(group!==old){html+='<div class="group">'+group+'</div>';old=group}
    html+='<button data-do="lesson" data-id="'+k+'" class="'+(L?.id===k?'chosen':'')+'" title="'+e(item.title)+'"><em>'+idLabel(k)+'</em><strong>'+e(item.title)+'</strong>'+(S.completed.includes(k)?ic('check'):'')+'</button>'
    count++
  }
  $('#menu').innerHTML=html||'<p class="muted" style="padding:18px">没有匹配的课题</p>'
  $('#mini').innerHTML='<div class="row"><b>近期活动</b><span>今日 '+S.events.filter(x=>x[0]===localDay()&&x[1]==='run').length+' 次测试</span></div>'+heat(S.events,15)
  icons()
}
function header(){
  $('#crumb').textContent=idLabel(L.id)+'   /   '+L.title
  $('#host').textContent=S.ssh.host?'SSH  ·  '+S.ssh.host.split('@').pop()+'   /   GPU '+S.ssh.gpu:'配置 SSH'
  $('#host').title='当前配置的主机，点击修改'
}
function storage(key,code,seq){
  saving=saving.then(async()=>{
    const success=await api.save(key,code)
    if(success&&key===L.id&&seq===rev){dirty=false;savedRev=seq;$('#saveState').textContent='已保存'}
    if(!success){toast('文件已被外部修改，请先另存为');return false}
    return true
  }).catch(()=>{toast('保存失败，请检查文件权限');return false})
  return saving
}
async function flush(){
  clearTimeout(saveTimer)
  if(dirty&&mode==='board')return storage(L.id,cm.getValue(),rev)
  return true
}
function setMode(next){
  if(mode==='board'&&cm&&lab)lab.code=cm.getValue()
  mode=next
  const ref=mode==='ref'
  $('#boardTab').classList.toggle('on',!ref)
  $('#refTab').classList.toggle('on',ref)
  $('#refTab').disabled=!lab.reference
  $('#fname').textContent=lab.name
  $('#saveState').textContent=ref?'只读 · 不改白板':dirty?'待保存':'本地白板'
  if(!lab.docs)lab.docs={}
  if(!lab.docs[mode])lab.docs[mode]=new CodeMirror.Doc(ref?lab.reference:lab.code,'python')
  cm.swapDoc(lab.docs[mode]);cm.setOption('readOnly',ref)
  $('#workbench').classList.toggle('reference',ref)
  renderRun();cm.refresh()
}
function renderRun(){
  $('#run').innerHTML=running?ic('square')+'停止':ic('play')+(mode==='ref'?'试跑参考':'运行')+' <small>F5</small>'
  $('#run').className=running?'danger':'primary'
  icons()
}
let switching=false
async function load(key){
  if(switching||!(await flush()))return
  switching=true
  try{
    const chosen=items().find(x=>x.id===key)||S.lessons[0]
    const obj=await api.lesson(chosen.id)
    if(!obj)return
    if(L&&tab==='study')readScroll[L.id]=$('#page .scroll')?.scrollTop||0
    L=chosen;lab=obj;mode='none';dirty=false;rev++
    setMode('board')
    nav();header()
    $('#menu .chosen')?.scrollIntoView({block:'nearest'})
    show('study')
    $('#page .scroll').scrollTop=readScroll[key]||0
  }finally{switching=false}
}
function show(which){
  if(tab==='study'&&L&&$('#page .scroll')&&which!=='study')readScroll[L.id]=$('#page .scroll').scrollTop
  if(tab==='article'&&lib.entry&&which!=='article')lib.entry.pos=$('#page .scroll')?.scrollTop||0
  tab=which;requestId++
  const tabs=[['study','讲义','book-open'],['library','教程库','library-big'],['ai','AI 助教','sparkles']]
  $('#tabs').innerHTML=tabs.map(([k,v,i])=>btn(k,v,i,k===tab||tab==='article'&&k==='library'?'active':'')).join('')+
    '<button data-do="expand" title="加宽阅读区">'+ic('columns-2')+'</button>'
  const f={study,library,article,ai,stats,custom,settings,guide}[tab]
  $('#page').innerHTML=f()
  icons()
  all('#page code.py').forEach(el=>{const s=el.textContent;el.textContent='';CodeMirror.runMode(s,'python',el)})
  if(tab==='library'){results();$('#list').scrollTop=lib.top}
  if(tab==='study')$('#page .scroll').scrollTop=readScroll[L.id]||0
  if(tab==='ai')$('#chat').scrollTop=$('#chat').scrollHeight
  if(tab==='article')$('#page .scroll').scrollTop=lib.entry.pos||0
}
const fonts=()=>btn('smaller','A−')+btn('bigger','A+')
function readBtn(key){
  const done=S.events.some(([date,k,id])=>date===localDay()&&k==='read'&&key===id)
  return btn('read',done?'今日已学':'标记学完',done?'check-check':'check','pale',key)
}
function study(){
  const id=L.id,own=S.custom[id],part=lab.body.split(/\n\n/),intro=part.shift()
  let title='<div class="row"><div class="tile-label"><span class="chip '+(L.tech==='TileLang'?'green':'')+'">'+e(L.tech)+'</span><span class="kicker">'+(own?'MY EXERCISE':'LAB  /  '+idLabel(id))+'</span></div><div class="row">'+fonts()+'</div></div>'
  const official=/^\d+$/.test(id)
  let extras=official?graphic(id):''
  if(official)extras+='<div class="question quick"><small>随堂快答 · 输入数字</small><p>'+e(questions[id][0])+'</p><div class="row"><input id="quick" type="number" step="any" placeholder="你的答案">'+btn('quick','检查','','pale')+'</div><p id="feedback" aria-live="polite"></p></div>'
  let foot=official?btn('related','相关阅读','library-big')+btn('next','下一课','arrow-right'):own?btn('editex','编辑题目','pencil'):''
  const expected=lab.expected?'<div class="callout">输出应含有 <code>'+e(lab.expected)+'</code></div>':''
  let hint=official?'<div class="prompt"><b>现在试试看</b><p>在右侧白板替换 TODO，并用测试检查结果。想从头写，可以在白板菜单中清空。卡住时再展开提示或对照参考。</p><div class="row">'+btn('hint','给我提示','lightbulb','line')+btn('askHint','问助教','sparkles','pale')+'</div><div id="hint" hidden></div></div>':''
  if(L.group==='syntax')hint=hint.replace('替换 TODO','把 pass 替换为一行代码')
  return '<div class="scroll">'+title+'<h1>'+e(L.title)+'</h1><article>'+md(intro)+expected+extras+md(part.join('\n\n'))+'</article>'+hint+'<small>白板按课独立保存 · F5 执行 · Ctrl+S 保存</small></div><div class="bottom">'+readBtn(id)+'<div class="spacer"></div>'+foot+'</div>'
}
function guide(){return '<div class="scroll"><div class="row">'+btn('study','返回本课','arrow-left')+fonts()+'</div><article>'+md(S.guide)+'</article></div>'}
function select(name,options,chosen){
  return '<select id="'+name+'">'+options.map(([k,t])=>'<option value="'+e(k)+'" '+(chosen===k?'selected':'')+'>'+e(t)+'</option>').join('')+'</select>'
}
const more=[
 ['Triton · 语法 API 速查','https://triton-lang.org/main/python-api/triton.language.html',[50,51,52,53,54,55,56,57,58,59,60,61]],
 ['Triton · 启动与掩码','https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html',[50,51,52,53]],
 ['KDA · FLA 的 Triton 源码','https://github.com/fla-org/flash-linear-attention/tree/668b8d5942d8770c4bde2e53540f1e31c3fdf803/fla/ops/kda',[62,63,64,65,66,67,68,69]],
 ['KDA · NVlabs 的 Blackwell 版本','https://github.com/NVlabs/kda/tree/f539baab8e46712eb03c88562fc9d9c4b0798aa3',[63,66,67,68,69]],
 ['KDA · Kernel Design Agents','https://nvlabs.github.io/kda/',[70,71,72,73]],
 ['KDA · Flash-KMeans','https://github.com/svg-project/flash-kmeans/pull/23',[70]],
 ['KDA · Cosmos3 cat-pad','https://github.com/sgl-project/sglang/pull/29281',[71]],
 ['KDA · QKNorm + split-RoPE','https://github.com/sgl-project/sglang/pull/29708',[72]],
 ['KDA · LTX-2 residual gate','https://github.com/sgl-project/sglang/pull/29361',[73]],
 ['Triton 官方 · Fused Attention','https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py',[31,33,34]],
 ['TileLang 官方 · FlashAttention','https://github.com/tile-ai/tilelang/tree/main/examples/flash_attention',[37]],
 ['Dao-AILab · FlashAttention','https://github.com/Dao-AILab/flash-attention',[32,33,34,35,36,37]],
 ['Sasha Rush · Triton Puzzles','https://github.com/srush/Triton-Puzzles',[1,13,48]]]
function library(){
  return '<div class="catalog"><div class="row"><h2>原教程库</h2>'+btn('guide','使用指南','info')+'</div><div class="search">'+ic('search')+'<input id="libQuery" placeholder="标题、路径或关键词" value="'+e(lib.q)+'"></div><div class="row">'+
    select('src',[['','所有来源'],...S.sources.map(s=>[s,s])],lib.src)+select('kind',[['','所有类型'],...new Set(S.rows.map(x=>x[1]))].map(v=>typeof v==='string'?[v,v]:v),lib.kind)+'</div><div class="row"><small id="match"></small>'+btn('relatedToggle','本课相关','link-2',lib.related?'pale':'')+'</div></div><div id="list" class="scroll"></div>'
}
function results(){
  const terms=lib.q.trim().toLowerCase().split(/\s+/)
  let rows=S.rows.map((row,i)=>[row,i]).filter(([[src,kind,title,path,ids]])=>
    (!lib.src||lib.src===src)&&(!lib.kind||lib.kind===kind)&&(!lib.related||ids.includes(+L.id))&&terms.every(w=>(title+' '+path+' '+src).toLowerCase().includes(w)))
  $('#match').textContent=rows.length+' 项本地索引'
  const additional=more.filter(([t,,ids])=>(!lib.related||ids.includes(+L.id))&&terms.every(w=>t.toLowerCase().includes(w)))
  let ext=additional.length&&!lib.src&&!lib.kind?'<details class="resources" '+(lib.q||lib.related?'open':'')+'><summary>GitHub 拓展阅读 · '+additional.length+'</summary>'+additional.map(([t,u])=>'<a target="_blank" rel="noopener" href="'+u+'">'+t+' ↗</a>').join('')+'</details>':''
  $('#list').innerHTML=ext+rows.map(([[src,k,t,path,ids],i])=>{
    let title=(t.includes(' / ')?t:t.split('/').pop()).replaceAll('_',' ').replace(/\.(md|ipynb)$/,'')
    if(title==='README')title=t.replace('/README.md','').replaceAll('_',' ')
    return '<button data-do="article" data-id="'+i+'" class="resource" title="'+e(path)+'"><span><small>'+e(src)+'  ·  '+e(k)+(ids.length?'   /   配套实验 '+ids.length:'')+'</small><b>'+e(title)+'</b></span><span>›</span></button>'
  }).join('')+(!rows.length&&!ext?'<p class="muted">没有匹配条目，请更换筛选条件。</p>':'')
}
async function openPage(i){
  lib.top=$('#list')?.scrollTop||0
  const token=++requestId,entry=await api.page(+i)
  if(requestId!==token)return
  lib.entry=entry;lib.idx=+i;show('article')
}
function article(){
  const a=lib.entry
  let body=a.quiz?a.quiz.map((q,i)=>{
    let ans=answers[lib.idx+'-'+i]
    return '<div class="question"><b>'+(i+1)+' · '+e(q.stem)+'</b>'+q.options.map((opt,j)=>btn('answer','ABCDXYZ'[j]+'. '+opt,'',ans===j?(q.answer===j?'correct':'wrong'):'',i+':'+j)).join('')+(ans===undefined?'':'<p>'+e(ans===q.answer?'回答正确。'+q.explain:'再想想，或展开解析。')+'</p><details><summary>查看解析</summary>'+e(q.explain)+'</details>')+'</div>'
  }).join(''):a.code!==undefined?'<pre><code class="'+(a.path.endsWith('.py')?'py':'')+'">'+e(a.code)+'</code></pre>':md(a.text,a.images)
  const sister=S.rows.map((v,i)=>[v,i]).filter(([[s,k,t]])=>s===a.src&&a.src==='huandu'&&a.title===t&&['正文','习题','解答','测验','参考'].includes(k))
  return '<div class="subbar">'+btn('library','目录','arrow-left')+'<div class="spacer"></div>'+fonts()+'<a target="_blank" rel="noopener" href="'+e(a.url)+'">原文 ↗</a></div><div class="scroll"><div class="kicker">'+e(a.src)+'   /   '+e(a.kind)+'</div><small>'+e(a.path)+'</small><div class="links">'+sister.map(([[,kind],i])=>btn('article',kind,'',i===lib.idx?'pale':'',i)).join('')+'</div><article>'+body+'</article></div><div class="bottom">'+readBtn('lib-'+lib.idx)+'<div class="spacer"></div><div class="links">'+a.ids.map(i=>btn('lesson','实验 '+idLabel(String(i)),'','line',i)).join('')+'</div></div>'
}
function stats(){
  const events=S.events,info=events.filter(([d])=>d===day)
  let count=k=>info.filter(([,kind])=>kind===k).length
  const kinds={run:'运行测试',read:'学完内容',solve:'白板通过',quiz:'答题正确'}
  return '<div class="scroll"><div class="kicker">ACTIVITY   /   学习记录</div><h1>每天的练习</h1><div class="filters">'+[['all','所有活动'],['read','阅读'],['run','测试'],['solve','通过'],['quiz','答题']].map(([k,t])=>btn('metric',t,'',activity===k?'on':'',k)).join('')+'</div><div class="calendar"><div class="row"><small>近 20 周 · 周一到周日 ↓</small>'+btn('today','今天')+'</div>'+heat(events,20,activity,day)+'<div class="legend">少 '+[0,1,2,3,4].map(i=>'<i class="cell l'+i+'"></i>').join('')+' 多</div></div><div class="row"><h2>'+day+'</h2><input id="date" type="date" max="'+localDay()+'" value="'+day+'"></div><div class="counts">'+Object.entries(kinds).map(([k,t])=>'<div><strong>'+count(k)+'</strong><small>'+t+'</small></div>').join('')+'</div><h3>当日活动</h3>'+
  info.filter(([,k])=>activity==='all'||k===activity).map(([,k,id,detail])=>{
    const it=items().find(x=>x.id===id)
    const entry=id.startsWith('lib-')?S.rows[+id.split('-')[1]]:null
    const result=detail?((detail.includes('ref')?'参考':'白板')+({ok:'成功',error:'失败',stop:'停止'}[detail.split('/')[1]]||'')):kinds[k]
    return '<div class="logitem"><span>'+e(it?.title||entry?.[2]||'本地脚本')+'</span><small>'+e(result)+'</small></div>'
  }).join('')+(!info.length?'<p class="muted">当天暂无活动。</p>':'')+'<div class="callout muted">每次执行计一次测试。学完、通过和答对按天去重。热度来自所选活动次数，依次为 0、1、2–3、4–6、7 次以上。旧版进度没有日期，仅保留总数。</div></div>'
}
function field(id,title,value='',type='text',placeholder=''){
  return '<label class="field">'+e(title)+(type==='area'?'<textarea id="'+id+'" placeholder="'+e(placeholder)+'">'+e(value)+'</textarea>':'<input id="'+id+'" autocomplete="off" type="'+type+'" value="'+e(value)+'" placeholder="'+e(placeholder)+'">')+'</label>'
}
function custom(){
  const c=S.custom[customKey]||{}
  return '<div class="scroll"><div class="kicker">PRACTICE   /   我的习题</div><h1>'+(customKey?'编辑':'添加')+'习题</h1>'+
    field('exTitle','题目',c.title,'text','例如：写一个带掩码的向量乘法')+field('exBody','题目描述 · 支持 Markdown',c.body,'area','输入、输出、限制和样例')+
    field('exStarter','初始白板 · 可选',c.starter,'area','可保留函数签名与断言')+
    field('exAnswer','参考代码 · 可选',c.solution,'area','保留在参考标签，默认不展示')+
    field('exTest','通过标记 · 建议填写',c.expected,'text','例如 PASS  向量乘法')+
    '<small>运行成功且输出含指定文本时记为通过。留空时需要正常退出并产生非空输出。修改模板不会覆盖已保存的白板。</small></div><div class="bottom">'+btn('study','返回')+'<div class="spacer"></div>'+btn('create','保存习题','check','primary')+'</div>'
}
function settings(){
  const labels={host:'用户名@主机或 SSH 别名',port:'端口',gpu:'物理 GPU 编号',timeout:'超时（秒）',python:'远端 Python',cuda:'CUDA 目录'}
  return '<div class="scroll"><h2>远程运行</h2><p class="muted">通过本机 OpenSSH 连接，密钥和主机指纹由系统管理。</p>'+
    Object.entries(labels).map(([k,v])=>field('cfg-'+k,v,S.ssh[k])).join('')+
    '<h2>AI 助教</h2><div class="mono">https://xiaogoutoken.com/v1</div>'+field('model','模型',S.model)+field('secret','服务商 API 密钥','','password',S.key?'已加密保存，留空不更改':'输入密钥')+
    '<label><input type="checkbox" id="removeKey"> 移除本机已保存密钥</label><p class="muted">使用当前 Windows 账户的 DPAPI 加密，仅向上述域名请求。提问可能消耗账户额度。</p></div><div class="bottom">'+btn('study','返回')+btn('probe','检测环境','activity','line')+'<div class="spacer"></div>'+btn('config','保存设置','save','primary')+'</div>'
}
function ai(){
  const history=chats[L.id]||=[]
  return '<div class="subbar"><span class="chip plum">'+e(S.model)+'</span><div class="spacer"></div>'+btn('settings','设置','settings-2')+btn('clearChat','清空','trash-2')+'</div><div id="chat" class="scroll">'+
  (!history.length?'<div class="coach"><span class="aibadge">'+ic('sparkles')+'</span><h2>哪里卡住了？</h2><p class="muted">可以先要一个提示，或一起看报错。</p>'+['只给一个思路，不要给答案','用一个很小的输入带我手算','帮我设计一个边界测试'].map(t=>btn('suggest',t,'arrow-up-right','line',t)).join('')+'</div>':'')+
  history.map(([role,text])=>'<div class="bubble '+role+'">'+(role==='assistant'?'<article>'+md(text)+'</article>':e(text))+'</div>').join('')+
  (attempts[L.id]?.busy?'<div class="muted">正在等待助教回答…</div>':'')+(attempts[L.id]?.error?'<div class="warning">'+e(attempts[L.id].error)+btn('retry','重新填入问题','rotate-ccw')+'</div>':'')+
  '</div><div class="compose"><small>发送给 xiaogoutoken.com · 本课标题、问题与本课最近 3 轮对话。勾选后另附所选内容。</small><div class="checks"><label><input type="checkbox" id="attachCode">附白板</label><label><input type="checkbox" id="attachLog">附运行输出</label></div><textarea id="question" placeholder="输入问题，Ctrl + Enter 发送"></textarea><div class="row"><small>会话只在本次打开期间保留</small>'+btn(S.key?'send':'settings',S.key?'发送':'配置密钥','send','primary')+'</div></div>'
}
async function send(){
  const k=L.id,q=$('#question').value.trim()
  if(!q||attempts[k]?.busy)return
  const code=$('#attachCode').checked?(mode==='board'?cm.getValue():lab.code):''
  const log=$('#attachLog').checked?$('#output').textContent:''
  const prior=chats[k].filter(a=>a[0]==='assistant'||a[0]==='user').slice(-6)
  chats[k].push(['user',q])
  attempts[k]={busy:true,q};show('ai')
  const r=await api.ask(k,q,code,log,prior).catch(()=>({error:'无法连接服务，请稍后重试'}))
  attempts[k]={q,error:r.error}
  if(r.text)chats[k].push(['assistant',r.text])
  else chats[k][chats[k].length-1][0]='unsent'
  if(k===L.id&&tab==='ai'){const draft=$('#question').value;show('ai');$('#question').value=draft}
}
async function record(kind,key){
  S.events=await api.mark(kind,key);nav()
}
async function run(probe=false){
  if(running){await api.stop();return}
  if(testing)return
  if(!S.ssh.host){show('settings');toast('请先保存 SSH 目标');return}
  if(!(await flush()))return
  const id=probe?'0':L.id,m=probe?'probe':mode
  testing=true
  try{
    const code=probe?(await api.check_source()):cm.getValue()
    const response=await api.start(id,code,m)
    if(response.error){toast(response.error);return}
    running=true;renderRun()
    const started=Date.now(),prefix=(probe?'环境检测':L.title+'  /  '+(m==='ref'?'参考':'白板'))+'  ·  GPU '+S.ssh.gpu+'\n'
    $('#status').className=''
    while(running){
      const {text,result}=await api.poll()
      const box=$('#output')
      if(box.textContent!==prefix+text){box.textContent=prefix+text;box.scrollTop=box.scrollHeight}
      $('#status').textContent='运行中  '+((Date.now()-started)/1000).toFixed(1)+' s'
      if(result){
        const {rc,stop,solved,time}=result
        let state=stop?'已停止':rc!==0?'失败 · '+rc:probe?'环境正常':solved?'白板通过':m==='ref'?'参考运行成功':'执行成功 · 未匹配通过标记'
        if(rc===255)box.textContent+='\n请检查 SSH 网络、端口和密钥。'
        $('#status').textContent=state+'   '+time+' s'
        $('#status').className=rc||stop?'fail':'pass'
        if(!rc&&!stop)$('#host').classList.add('ok')
        if(solved&&!S.completed.includes(id))S.completed.push(id)
        S.events=await api.history();nav()
        if(tab==='stats')show('stats')
        break
      }
      await new Promise(resolve=>setTimeout(resolve,230))
    }
  }finally{testing=false;running=false;renderRun()}
}
function formData(ids){return Object.fromEntries(ids.map(k=>[k,$('#'+k).value.trim()]))}
function setCode(text){
  if(mode!=='board'){toast('请先回到我的白板');return}
  cm.operation(()=>{cm.replaceRange(text,{line:0,ch:0},{line:cm.lastLine(),ch:cm.getLine(cm.lastLine()).length});cm.setCursor(0,0)})
  cm.focus();toast('已更改白板，Ctrl+Z 可撤销')
}
async function action(cmd,id){
  switch(cmd){
    case 'nav':document.body.classList.remove('reading','full');document.body.classList.toggle('nonav');break
    case 'full':document.body.classList.remove('reading');document.body.classList.toggle('full');break
    case 'expand':document.body.classList.toggle('reading');break
    case 'lesson':{
      const keep=tab==='article'
      const pos=keep?$('#page .scroll').scrollTop:0
      await load(id)
      if(keep){lib.entry.pos=pos;show('article')}
      return}
    case 'quick':{
      const value=$('#quick').value.trim(),q=questions[L.id],id=L.id
      if(!value)return toast('先输入预测结果')
      const ok=Number(value)===q[1]
      $('#feedback').textContent=(ok?'正确！':'再试一次。')+q[2]
      $('#feedback').style.color=ok?'#087d68':'#9e5528'
      if(ok)await record('quiz',id)
      break}
    case 'filter':filter=id;nav();break
    case 'next':{const a=learningPath();return load(a[(a.findIndex(x=>x.id===L.id)+1)%a.length].id)}
    case 'save':if(mode==='board'&&await flush()){if(await api.save(L.id,cm.getValue()))toast('白板已保存')}else if(mode==='ref')toast('参考代码只读');break
    case 'wrap':cm.setOption('lineWrapping',!cm.getOption('lineWrapping'));break
    case 'find':cm.focus();cm.execCommand('findPersistent');break
    case 'board':case 'ref':if((cmd==='board'||lab.reference)&&await flush())setMode(cmd);break
    case 'run':return run()
    case 'clear':if(!running)$('#output').textContent='';break
    case 'copy':await navigator.clipboard.writeText($('#output').textContent);toast('已复制');break
    case 'files':{
      const f=$('#fileMenu');f.hidden=!f.hidden
      f.innerHTML=btn('open','打开 Python 文件','folder-open')+btn('export','另存为…','save')+btn('folder','练习目录','folder')+btn('custom','新建自定义题','plus')+
        (mode==='board'?btn('blank','清空白板','eraser')+btn('restore','恢复练习模板','rotate-ccw')+(lab.reference?btn('seed','将参考填入白板','copy'):''):'')
      icons();break}
    case 'restore':setCode(lab.template);break
    case 'blank':setCode('');break
    case 'seed':setCode(lab.reference);break
    case 'folder':return api.folder()
    case 'open':case 'export':{
      if(!(await flush()))return
      const f=await api.open_script(cmd==='open'?null:cm.getValue())
      if(f){openDocs[f.id]=f;filter='全部';$('#query').value='';await load(f.id)}break}
    case 'smaller':case 'bigger':zoom=Math.max(13,Math.min(23,zoom+(cmd==='bigger'?1:-1)));document.documentElement.style.setProperty('--size',zoom+'px');break
    case 'read':await record('read',id);toast('已计入今天的学习记录');$('.bottom [data-do=read]').outerHTML=readBtn(id);icons();break
    case 'metric':activity=id;show('stats');break
    case 'today':day=localDay();show('stats');break
    case 'day':day=id;show('stats');break
    case 'hint':{
      const h=$('#hint'),steps=lab.body.split('### ')[L.group==='syntax'?2:1]?.split('\n').slice(1).join('\n')||lab.body
      h.hidden=!h.hidden;h.innerHTML='<article>'+md(steps.split(/[。！？]/).slice(0,2).join('。')+'。')+'</article>';h.scrollIntoView({block:'nearest'});break}
    case 'related':lib={src:'',kind:'',q:'',related:true,top:0};show('library');break
    case 'relatedToggle':lib.related=!lib.related;lib.top=0;show('library');break
    case 'article':return openPage(id)
    case 'answer':{
      const [i,j]=id.split(':').map(Number),key=lib.idx+'-'+i
      answers[key]=j;lib.entry.pos=$('#page .scroll').scrollTop
      if(lib.entry.quiz[i].answer===j)await record('quiz','lib-'+lib.idx+'-'+i)
      show('article');break}
    case 'custom':case 'editex':customKey=cmd==='editex'?L.id:'';show('custom');break
    case 'create':{
      const v=formData(['exTitle','exBody','exStarter','exAnswer','exTest'])
      if(!v.exTitle){toast('请填写题目');break}
      const c={title:v.exTitle,body:v.exBody,starter:v.exStarter,solution:v.exAnswer,expected:v.exTest}
      const k=await api.exercise(customKey,c);S.custom[k]=c
      filter='自建';$('#query').value='';await load(k);toast('已保存到自建习题');break}
    case 'config':case 'probe':{
      const cfg=Object.fromEntries(Object.keys(S.ssh).map(k=>[k,$('#cfg-'+k).value.trim()]))
      const model=$('#model').value.trim()
      const r=await api.configure(cfg,model,$('#secret').value,$('#removeKey').checked)
      $('#secret').value=''
      if(!r.ok){toast(r.error);break}
      Object.assign(S,{ssh:cfg,model,key:r.key});header();$('#host').classList.remove('ok')
      show('study');toast('设置已保存');if(cmd==='probe'&&!running)await run(true);break}
    case 'suggest':$('#question').value=id;$('#question').focus();break
    case 'askHint':show('ai');$('#question').value='请给我本课的第一步提示，不要直接给代码。';break
    case 'send':return send()
    case 'retry':$('#question').value=attempts[L.id].q;break
    case 'clearChat':if(!attempts[L.id]?.busy){chats[L.id]=[];delete attempts[L.id];show('ai')}break
    case 'stats':case 'guide':case 'study':case 'ai':case 'settings':case 'library':show(cmd==='library'&&tab!=='article'&&tab!=='library'&&lib.entry?'article':cmd);break
  }
}
function grip(el,mode){
  const work=$('#workbench'),study=$('#study')
  $(el).onpointerdown=ev=>{
    const target=ev.currentTarget;target.setPointerCapture(ev.pointerId)
    target.onpointermove=a=>{
      if(mode==='h'){
        document.body.classList.remove('reading')
        const l=study.getBoundingClientRect().left
        study.style.width=Math.max(315,Math.min(a.clientX-l,innerWidth-l-410))+'px'
      }else{
        const box=work.getBoundingClientRect()
        work.style.setProperty('--term',Math.max(105,Math.min(box.bottom-a.clientY,box.height-258))+'px')
      }
    }
    target.onlostpointercapture=()=>target.onpointermove=null
  }
}
async function init(){
  api=window.pywebview.api;S=await api.boot()
  cm=CodeMirror($('#code'),{mode:'python',lineNumbers:true,indentUnit:4,indentWithTabs:false,smartIndent:true,
    lineWrapping:true,matchBrackets:true,autoCloseBrackets:true,styleActiveLine:true,
    extraKeys:{'Tab':c=>c.somethingSelected()?c.indentSelection('add'):c.execCommand('insertSoftTab'),'Shift-Tab':'indentLess','Ctrl-/':'toggleComment'}})
  cm.on('change',()=>{
    if(mode!=='board'||!L)return
    dirty=true;rev++;$('#saveState').textContent='编辑中';clearTimeout(saveTimer);saveTimer=setTimeout(flush,400)
  })
  new ResizeObserver(()=>cm.refresh()).observe($('#code'))
  document.addEventListener('click',ev=>{
    const link=ev.target.closest('a')
    if(link){
      if(!/^https:\/\//i.test(link.getAttribute('href')||'')){
        ev.preventDefault()
        if(tab==='article'&&link.hash&&link.getAttribute('href').startsWith('#')){
          const match=all('article h2,article h3').find(h=>h.textContent.includes(decodeURIComponent(link.hash.slice(1))))
          match?.scrollIntoView()
        }else if(tab==='article'){
          let a=lib.entry,path=new URL(link.getAttribute('href'),'https://local/'+a.path).pathname.slice(1)
          const idx=S.rows.findIndex(([src,,,file])=>src===a.src&&file===decodeURIComponent(path))
          if(idx>=0)openPage(idx);else toast('相对链接请通过原文查看')
        }else toast('请从左侧目录选择对应实验')
      }else{link.target='_blank';link.rel='noopener noreferrer'}
      return
    }
    const row=ev.target.closest('[data-do]')
    if(row?.dataset.do!=='files')$('#fileMenu').hidden=true
    if(row&&!row.disabled)action(row.dataset.do,row.dataset.id).catch(()=>toast('操作失败，请检查连接或本地文件'))
  })
  document.addEventListener('keydown',ev=>{
    let key=ev.key.toLowerCase()
    if(key==='enter'&&ev.target.id==='quick'){action('quick');return}
    if(ev.ctrlKey&&key==='enter'&&ev.target.id==='question'){ev.preventDefault();send();return}
    const cmd=key==='f5'?'run':ev.ctrlKey?({s:'save',o:'open',n:'custom',enter:'run'}[key]):null
    if(cmd){ev.preventDefault();action(cmd)}
    if(key==='escape')$('#fileMenu').hidden=true
  })
  $('#query').oninput=nav
  $('#page').oninput=ev=>{
    const n=ev.target
    if(['src','kind','libQuery'].includes(n.id)){lib[n.id==='libQuery'?'q':n.id]=n.value;lib.top=0;results();$('#list').scrollTop=0}
    if(n.id==='date'&&n.value){day=n.value;show('stats')}
    if(n.id==='sim'||n.id==='causal'){
      if(n.id==='sim')draws[L.id].v=+n.value;else draws[L.id].causal=n.checked
      const doc=document.createElement('div');doc.innerHTML=graphic(L.id)
      for(const part of ['.viz svg','.viz p','.viz small','.slider span'])$(part).replaceWith(doc.querySelector(part))
    }
  }
  document.addEventListener('dragover',ev=>ev.preventDefault())
  document.addEventListener('drop',ev=>ev.preventDefault())
  grip('#grip','h');grip('#vertical','v')
  await load(String(S.last))
  window.ready=true
}
window.addEventListener('pywebviewready',()=>init().catch(err=>{toast('界面启动失败 · '+err.message);console.error(err)}))
