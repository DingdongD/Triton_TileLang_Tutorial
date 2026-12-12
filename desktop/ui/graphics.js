// Interactive toy inputs, calculated locally and kept separate from GPU results.
const draws = {}
function vizMode(id) {
  const i=Number(id)
  if([15,39,45].includes(i))return 'rotation'
  if([8,14,38,40].includes(i))return 'normal'
  if ([30,31,33,34,35,37,42].includes(i)) return 'attn'
  if ([4,6,7,19,23,25,48,49].includes(i)) return 'mm'
  if ([3,8,13,14,21,22,26,27,29,32,38,40,45].includes(i)) return 'prob'
  if ([2,20,28,44].includes(i)) return 'trans'
  return 'block'
}
function graphic(key){
  const type=vizMode(key)
  const m=draws[key] ||= {v:type==='attn'?7:type==='block'?19:type==='mm'?1:type==='trans'?7:12, causal:![33,35,37].includes(+key)}
  let svg='', caption='', result='', title='', low=1, high=24, unit=''
  function rect(x,y,w,h,fill,rad=3,stroke='none'){
    svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+rad+'" fill="'+fill+'" stroke="'+stroke+'" />'
  }
  function txt(x,y,s,col='#5d7394',size=11){
    svg+='<text x="'+x+'" y="'+y+'" text-anchor="middle" fill="'+col+'" font-size="'+size+'" font-family="Segoe UI, Microsoft YaHei UI">'+s+'</text>'
  }
  let v=+m.v
  if(type==='rotation'){
    high=36;title='旋转与向量夹角';unit=(v*10)+'°'
    const a=v*Math.PI/18,x=76+54*Math.cos(a),y=76-54*Math.sin(a)
    svg+='<circle cx="76" cy="76" r="54" fill="white" stroke="#c6d4eb"/><path d="M10 76H142 M76 10V142" stroke="#c6d4eb"/><path d="M76 76H130" stroke="#94a3cf" stroke-width="3"/><path d="M76 76L'+x+' '+y+'" stroke="#345ce0" stroke-width="3"/><circle cx="'+x+'" cy="'+y+'" r="5" fill="#08aa92"/>'
    for(let i=0;i<=160;i++)rect(174+i,76-47*Math.cos(i*Math.PI/80),2,3,'#5571ee',1)
    rect(174,76,160,1,'#c2cfea');rect(174+v*160/36,24,1,105,'#1d9788')
    txt(76,154,'单位向量');txt(254,152,'cos θ = '+Math.cos(a).toFixed(2))
    result='模长 1';caption='旋转后坐标为 ('+Math.cos(a).toFixed(2)+', '+Math.sin(a).toFixed(2)+')。拖动角度，观察方向变化与模长守恒。'
  }else if(type==='normal'){
    title='去均值与均方根';high=20;unit='偏移 '+(v-10)
    const row=[1,4,-2,3,-1,0].map(a=>a+v-10)
    const avg=row.reduce((a,b)=>a+b)/row.length
    const rms=a=>Math.sqrt(a.reduce((s,b)=>s+b*b,0)/a.length+1e-5)
    const delta=row.map(a=>a-avg)
    for(let i=0;i<6;i++){
      const x=16+i*57
      ;[row[i]/rms(row),delta[i]/rms(delta)].forEach((val,j)=>{
        let h=Math.abs(val)*29;rect(x+18*j,76-(val>0?h:0),16,h||1,j?'#09aa93':'#4c69e0',3)
      })
      txt(x+17,151,row[i])
    }
    rect(6,76,346,1,'#95a2ba');result='输入均值 '+avg.toFixed(2)
    caption='蓝色为 RMSNorm，绿色为 LayerNorm。统一平移输入，观察哪种归一化会消去偏移。'
  }else if(type==='attn'){
    title='注意力权重'; high=10; unit='查询行 '+v
    let scores=Array.from({length:10},(_,j)=>Math.sin(v*1.75+j*1.33)*1.8+.3*Math.cos(j*v))
    let weights=scores.map((a,i)=>m.causal&&i>=v?0:Math.exp(a))
    let sum=weights.reduce((a,b)=>a+b,0); weights=weights.map(a=>a/sum)
    for(let i=0;i<10;i++)for(let j=0;j<10;j++){
      let visible=!m.causal||j<=i
      const opacity=.16+.72*(1+(Math.sin((i+1)*1.75+j*1.33)*1.8+.3*Math.cos(j*(i+1)))/2.1)/2
      rect(11+j*13,9+i*13,11,11,visible?'rgba(56,92,224,'+opacity+')':'#e2e8f2',2)
    }
    rect(8,6+(v-1)*13,133,17,'none',4,'#1134c3')
    txt(74,155,'Q × Kᵀ   /   10 × 10')
    for(let j=0;j<10;j++){
      const h=weights[j]/Math.max(...weights)*91
      rect(168+j*18,132-h,13,h||2,h?'#0eaf98':'#d4ddeb',3)
      txt(174+j*18,148,j+1)
    }
    txt(252,22,'第 '+v+' 行 · Softmax 后的概率', '#365274',12)
    result='行和 '+weights.reduce((a,b)=>a+b,0).toFixed(3)
    caption='第 '+v+' 个查询可以看到 '+(m.causal?v:10)+' 个键。权重最高的是第 '+(weights.indexOf(Math.max(...weights))+1)+' 个键。'
  }else if(type==='mm'||type==='trans'){
    const mm=type==='mm'
    title=mm?'沿 K 累加':'转置地址映射'; high=mm?4:24;unit=mm?'第 '+v+' 段':'元素 '+(v-1)
    const dims=mm?[[4,4],[4,4],[4,4]]:[[4,6],[6,4]]
    dims.forEach(([rows,cols],t)=>{
      const size=mm?22:20,x0=mm?15+t*117:t===0?22:237,y0=mm?30:t===0?37:17
      for(let r=0;r<rows;r++)for(let c=0;c<cols;c++){
        const selected=mm?(t===0?c===v-1:t===1?r===v-1:true):(t===0?r*6+c:c*6+r)===v-1
        rect(x0+c*size,y0+r*size,size-3,size-3,!selected?'#dee6f4':mm&&t===2?'rgba(86,95,222,'+(.15+.16*v)+')':t===0?'#4c6af0':'#0bb39b')
        if(!mm)txt(x0+c*size+8,y0+r*size+12,t===0?r*6+c:c*6+r,selected?'white':'#607598',9)
      }
      txt(x0+cols*size/2,151,mm?['A · 列','B · 行','C · 累加'][t]:['X   4 × 6','Xᵀ   6 × 4'][t])
    })
    if(mm){txt(116,79,'×','#8394ae',20);txt(233,79,'→','#8394ae',18)}
    else txt(188,78,'→','#8394ae',24)
    result=mm?v+' / 4':'偏移 '+((v-1)%6*4+Math.floor((v-1)/6))
    caption=mm?'高亮的一列和一行贡献一个外积。累加 '+v+' 段后，每个输出位置已有 '+v+' 项贡献。':'输入 ['+Math.floor((v-1)/6)+', '+((v-1)%6)+'] 与输出 ['+((v-1)%6)+', '+Math.floor((v-1)/6)+'] 保存相同的值。'
  }else if(type==='prob'){
    title='稳定 Softmax'; high=30;unit='温度 '+(v/10).toFixed(1)
    const x=[2,-1,3,0,5,1,-2,4],a=x.map(n=>Math.exp((n-5)/(v/10))),p=a.map(z=>z/a.reduce((s,b)=>s+b))
    p.forEach((p,i)=>{let h=107*p;rect(16+i*42,122-h,27,h||1,i===4?'#02a990':'#7896ed');txt(29+i*42,113-h,(100*p).toFixed(1)+'%','#475e86',10);txt(29+i*42,141,x[i])})
    result='最大 '+(Math.max(...p)*100).toFixed(1)+'%'
    caption='横轴是 8 个输入值。降低温度会让最高分得到更多权重。对照归约前后的数值范围。'
  }else{
    title='分块与边界'; high=24; unit='N = '+v
    for(let i=0;i<24;i++){
      let r=Math.floor(i/8),c=i%8
      let x=66+c*35,y=15+r*44
      if(!c)txt(30,y+20,'块 '+r)
      rect(x,y,30,30,i>=v?'#e1e7f2':r===Math.ceil(v/8)-1?'#09a990':'#4c69e0',6)
      txt(x+15,y+19,i,i<v?'white':'#9fadc3',12)
    }
    result=Math.ceil(v/8)+' 个块'
    caption='每块 8 项，末块有效 '+((v-1)%8+1)+' 项。灰色位置无需读写，绿色是末块的有效范围。'
  }
  return '<div class="viz"><div class="row"><b>'+title+'</b><small>交互示意 · '+result+'</small></div><svg viewBox="0 0 360 162" role="img" aria-label="'+title+'">'+svg+'</svg><div class="slider"><span>'+unit+'</span><input type="range" id="sim" min="'+low+'" max="'+high+'" value="'+v+'">'+(type==='attn'?'<label><input type="checkbox" id="causal" '+(m.causal?'checked':'')+'>因果</label>':'')+'</div><p>'+caption+'</p></div>'
}
function heat(events,weeks,field='all',selected=''){
  let d=new Date();d.setHours(12,0,0,0)
  const today=localDay(d),offset=(d.getDay()+6)%7
  d.setDate(d.getDate()-(weeks-1)*7-offset)
  let items='',max=0,days=0
  for(let i=0;i<weeks*7;i++){
    let key=localDay(d), n=events.filter(([date,k])=>date===key&&(field==='all'||k===field)).length
    let level=n===0?0:n===1?1:n<=3?2:n<7?3:4
    if(n>0)days++
    items+='<button title="'+key+' · '+n+' 次" class="cell l'+level+(key===selected?' selected':'')+'" '+(key>today?'disabled':'data-do="day" data-id="'+key+'"')+'></button>'
    d.setDate(d.getDate()+1)
  }
  return '<div class="heat" style="--weeks:'+weeks+'">'+items+'</div>'
}
function localDay(d=new Date()){
  return d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0')
}
