/* ============ 9 Oct: eq-like check + clean retrain ============ */
(function(){
  const Q=__EQCHK__,C={eq:'var(--eq)',px:'var(--w03)',no:'var(--noise)',su:'var(--su)'},NM={eq:'earthquake',px:'explosion',no:'noise',su:'surface event'};
  // moveout of the explosion
  {const svg=document.getElementById('c-xmove'),W=480,H=300,m={l:52,r:16,t:30,b:40},xs=v=>m.l+v/90*(W-m.l-m.r),ys=v=>m.t+(1-v/14)*(H-m.t-m.b);
   axes(svg,W,H,m,xs,ys,[0,20,40,60,80],[0,4,8,12],'distance from ComCat epicentre (km)','delay after first pick (s)','Explosion uw61898676: moveout',t=>t,t=>t);
   const P=Q.move,n=P.length,mx=P.reduce((a,p)=>a+p[1],0)/n,my=P.reduce((a,p)=>a+p[2],0)/n,b=P.reduce((a,p)=>a+(p[1]-mx)*(p[2]-my),0)/P.reduce((a,p)=>a+(p[1]-mx)**2,0),a0=my-b*mx;
   el('line',{x1:xs(10),y1:ys(a0+b*10),x2:xs(88),y2:ys(a0+b*88),stroke:'var(--muted)','stroke-dasharray':'4 3'},svg);
   el('text',{x:xs(88),y:ys(a0+b*88)-8,'text-anchor':'end'},svg).textContent=`fit: ${(1/b).toFixed(1)} km/s`;
   P.forEach(p=>{const tg=p[0]==='UW.LOKMT'||p[0]==='UW.LTY',d=el('circle',{cx:xs(p[1]),cy:ys(p[2]),r:5,fill:tg?'var(--surface)':'var(--w03)',stroke:'var(--w03)','stroke-width':2},svg);
     d.addEventListener('mousemove',e=>showTip(e,`${p[0]}${tg?' (missed trace)':''}<br>${p[1]} km · +${p[2]} s`));d.addEventListener('mouseleave',hideTip)});}
  // QuakeXNet per station
  {const svg=document.getElementById('c-qxn'),W=480,H=300,m={l:40,r:10,t:30,b:66},T=Q.traces,ev=[3214388,1361143,862353,1476098],evl={3214388:'explosion',1361143:'Rainier 2013',862353:'MSH 2003',1476098:'MSH 2013'};
   const ys=v=>m.t+(1-v)*(H-m.t-m.b),gap=10,bw=(W-m.l-m.r-gap*(ev.length-1))/T.length;
   axes(svg,W,H,m,()=>0,ys,[],[0,.25,.5,.75,1],null,'probability','QuakeXNet per station',()=>'',t=>t.toFixed(2));
   let x=m.l;ev.forEach(o=>{const r=T.filter(t=>t.orid===o),x0=x;r.forEach(t=>{let acc=0;['eq','px','su','no'].forEach(k=>{const h=t.q[k];el('rect',{x:x+.5,y:ys(acc+h),width:bw-1,height:Math.max(ys(acc)-ys(acc+h),0),fill:C[k]},svg);acc+=h});
     if(t.tgt)el('circle',{cx:x+bw/2,cy:H-m.b+8,r:3.5,fill:'var(--surface)',stroke:'var(--fg)','stroke-width':1.5},svg);
     const hit=el('rect',{x,y:m.t,width:bw,height:H-m.t-m.b,fill:'transparent'},svg);hit.addEventListener('mousemove',e=>showTip(e,`${t.sta} ${t.ch} (${t.nc}-comp)${t.tgt?' · missed trace':''}<br>`+['eq','px','su','no'].map(k=>`${NM[k]} ${t.q[k].toFixed(2)}`).join('<br>')+`<br>base model eq ${t.qb.eq.toFixed(2)}`));hit.addEventListener('mouseleave',hideTip);x+=bw});
     el('text',{x:(x0+x)/2,y:H-m.b+(ev.indexOf(o)%2?46:30),'text-anchor':'middle'},svg).textContent=evl[o];x+=gap});
   const lg=document.createElement('div');lg.className='legend';lg.style.marginTop='6px';lg.innerHTML=['eq','px','su','no'].map(k=>`<span><svg width="12" height="12"><rect width="12" height="12" fill="${C[k]}"/></svg>${NM[k]}</span>`).join('');svg.parentNode.insertBefore(lg,svg.nextSibling);}
  {const c=Q.control,pc=v=>Math.round(v/c.n*100)+'%';
   document.getElementById('qxn-ctl').innerHTML=`<div class="key"><div class="v num">${pc(c.su)}</div><div class="l">QuakeXNet's top class on ${c.n} random dev su traces our picker finds: surface event. This is the reference.</div></div><div class="key"><div class="v num">${pc(c.eq)}</div><div class="l">Same traces called earthquake (${c.eq} of ${c.n}). So an earthquake call on one trace is weak evidence alone.</div></div><div class="key"><div class="v num">${pc(c.px)}</div><div class="l">Called explosion. Noise: ${c.no}.</div></div>`;}
  // cleaning
  {const c=Q.clean,f=v=>v.toLocaleString('en-US');
   document.getElementById('clean-keys').innerHTML=`<div class="key"><div class="v num">${c.n_events}<small>of ${f(c.n_all)}</small></div><div class="l">su events removed (${(c.n_events/c.n_all*100).toFixed(1)}%). ${c.volc.Other||0} had no picking station within 50 km of any volcano; ${c.single} were picked on one station only.</div></div><div class="key"><div class="v num">${c.n_traces}</div><div class="l">Traces removed: ${c.traces.train} train, ${c.traces.dev} dev, ${c.traces.test} test. ${c.reasons.explosion_comcat} of them are the explosion.</div></div><div class="key"><div class="v num">${f(9943)}</div><div class="l">Train traces left (was ${f(10136)}). Dev 1,062 (was 1,095), test 1,321 (was 1,346).</div></div>`;
   const svg=document.getElementById('c-fardist'),W=480,H=300,m={l:56,r:12,t:30,b:40},h=c.hist,xs=v=>m.l+v/210*(W-m.l-m.r),ymax=Math.max(...h),ly=v=>Math.log10(v+1)/Math.log10(ymax+1),ys=v=>m.t+(1-ly(v))*(H-m.t-m.b);
   axes(svg,W,H,m,xs,ys,[0,50,100,150,200],[0,10,100,1000],'earliest-pick station to nearest volcano (km)','events (log scale)','Where su events are first picked',t=>t===200?'≥200':t,t=>t);
   h.forEach((v,i)=>{if(!v)return;const r=el('rect',{x:xs(i*10)+1,y:ys(v),width:xs(10)-xs(0)-2,height:ys(0)-ys(v),fill:i>=5?'var(--bad)':'var(--su)',opacity:.85},svg);r.addEventListener('mousemove',e=>showTip(e,`${i*10}–${i*10+10} km: ${v} events`));r.addEventListener('mouseleave',hideTip)});
   el('line',{x1:xs(50),x2:xs(50),y1:m.t,y2:H-m.b,stroke:'var(--fg)','stroke-dasharray':'4 3'},svg);el('text',{x:xs(50)+4,y:m.t+12},svg).textContent='50 km';
   document.getElementById('t-far').innerHTML=c.top.map(r=>`<tr><td><code>${r[0]}</code></td><td class="r num">${r[1]}</td><td class="r num">${r[2]}</td><td>${r[3]}</td><td>${r[4].replace('_',' ')}</td></tr>`).join('');}
  // comparison
  const R=Q.cmp,st=document.getElementById('cmp-status');
  const PAIRS=[['v4 · seed 0','v4_scratch_eqclass_gaussian','v4c_s0','var(--v4)'],['v4 · seed 1','v4s_s1','v4c_s1','var(--v4)'],['v3 · seed 0','v3_scratch_eqpeak01_gaussian','v3c_s0','var(--w01)'],['v3 · seed 1','v3s_s1','v3c_s1','var(--w01)']];
  const get=(run,set)=>R.find(r=>r.run===run&&r.eval_set===set);
  if(!R.length||!PAIRS.some(p=>get(p[2],'clean'))){st.innerHTML='<p><span class="pill wip">running</span> <span class="muted">The four retrains are still training. This part fills in when they finish.</span></p>';document.getElementById('c-cmp').closest('.cols').style.display='none';document.getElementById('t-cmp').closest('.card').style.display='none'}
  function dumb(id,key,lo,hi,ttl,x0,x1){const svg=document.getElementById(id),W=480,H=320,m={l:96,r:20,t:30,b:40},xs=v=>m.l+(v-x0)/(x1-x0)*(W-m.l-m.r),rh=(H-m.t-m.b)/PAIRS.length,tk=[];for(let v=x0;v<=x1+1e-9;v+=.02)tk.push(+v.toFixed(2));
    axes(svg,W,H,m,xs,()=>0,tk,[],ttl,null,null,t=>t.toFixed(2),()=>'');
    PAIRS.forEach((p,i)=>{const cy=m.t+rh*(i+.5);el('text',{x:m.l-10,y:cy+4,'text-anchor':'end',style:'font-family:var(--f-body)'},svg).textContent=p[0];
      [[p[1],'var(--pn)',-7,'old data'],[p[2],p[3],7,'cleaned data']].forEach(([run,c,dy,lab])=>{const r=get(run,'clean');if(!r)return;const y=cy+dy;
        if(lo&&r[lo]!=null)el('line',{x1:xs(r[lo]),x2:xs(r[hi]),y1:y,y2:y,stroke:c,'stroke-width':2,opacity:.5},svg);
        const d=el('circle',{cx:xs(r[key]),cy:y,r:5.5,fill:c},svg);d.addEventListener('mousemove',e=>showTip(e,`${p[0]}, trained on ${lab}<br>${r[key].toFixed(3)}${lo?` [${r[lo].toFixed(3)}–${r[hi].toFixed(3)}]`:''}<br>thr ${r.thr} · dev FP/h ${r.dev_fp_per_hr.toFixed(1)}`));d.addEventListener('mouseleave',hideTip)})})}
  if(R.length){dumb('c-cmp','test_recall','test_recall_lo','test_recall_hi','test recall, clean test set',.76,.92);dumb('c-cmpdev','dev_recall',null,null,'dev recall, clean dev set',.76,.92);
    const rows=[];const lab={v4_eqclass_gaussian:'v4 locked (fine-tuned from v2)'};PAIRS.forEach(p=>{lab[p[1]]=p[0];lab[p[2]]=p[0]});
    const order=[...PAIRS.flatMap(p=>[p[1],p[2]]),'v4_eqclass_gaussian'];
    order.forEach(run=>['old','clean'].forEach(set=>{const r=get(run,set);if(!r)return;const nw=/c_s\d$/.test(run);
      rows.push(`<tr${set==='clean'?' style="font-weight:600"':''}><td>${lab[run]}</td><td>${nw?'cleaned':'old'}</td><td>${set}</td><td class="r num">${r.thr}</td><td class="r num">${r.dev_recall.toFixed(3)}</td><td class="r num">${r.dev_fp_per_hr.toFixed(1)}</td><td class="r num">${r.test_recall.toFixed(3)} [${r.test_recall_lo.toFixed(3)}–${r.test_recall_hi.toFixed(3)}]</td><td class="r num">${r.test_2023_recall.toFixed(3)}</td><td class="r num">${r.test_hood_recall.toFixed(3)}</td><td class="r num">${r.test_mae_s.toFixed(2)}</td><td class="r num">${Math.round(r.eq_fp*100)}%</td></tr>`)}));
    document.getElementById('t-cmp').innerHTML=rows.join('');
    document.getElementById('find-cmp').innerHTML=__EQCHKFIND__;}
})();
