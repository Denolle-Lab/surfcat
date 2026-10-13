
/* ============ Marine 7 Oct, item 1: augmentation loss ablation ============ */
(function(){
  const A=__AUGL__,RUNS=[['v4_scratch_eqclass_gaussian','v4 (scratch, s0)'],['v3_scratch_eqpeak01_gaussian','v3 (scratch, s0)'],['v2_eq_gaussian','v2']];
  const STEP={EventStack:'second su event stacked in',EqNegative:'earthquake-only window',EqOverlay:'earthquake added on top',RealNoise:'real noise (SNR −5 to 20 dB)',BandwidthSim:'down-sampled to 50/40 Hz',ComponentDropout:'horizontals zeroed',Gaps:'data gaps',PolarityGain:'polarity flip and gain'};
  let cur=RUNS[0][0];
  const chips=document.getElementById('augl-chips');
  RUNS.forEach(([r,lab])=>{const b=document.createElement('button');b.className='b';b.textContent=lab;b.setAttribute('aria-pressed',r===cur);b.onclick=()=>{cur=r;[...chips.children].forEach(x=>x.setAttribute('aria-pressed',x===b));draw()};chips.appendChild(b)});
  function ladder(){
    const a=A[cur],c=a.c,fired=Object.fromEntries(a.fired.map(f=>[f[0],f])),svg=document.getElementById('c-augl'),W=960,m={l:250,r:80,t:34,b:34};svg.innerHTML='';
    const only=Object.keys(STEP).map(k=>['only_'+k,k]).filter(x=>c[x[0]]).sort((p,q)=>c[q[0]][0]-c[p[0]][0]);
    const drop=Object.keys(STEP).map(k=>['drop_'+k,k]).filter(x=>c[x[0]]).sort((p,q)=>c[p[0]][0]-c[q[0]][0]);
    const groups=[['Reference',[['dev','dev, no augmentation'],['clean','train, no augmentation'],['window','train, window cut only'],['full','train, full augmentation'],['full_trainmode','full augmentation, train mode']]],
      ['One step on its own',only.map(([k,s])=>[k,STEP[s]])],['Everything except one step',drop.map(([k,s])=>[k,'all but: '+STEP[s]])]];
    const RH=19,GH=26;let H=m.t;groups.forEach(g=>H+=GH+g[1].length*RH);H+=m.b;svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
    const vals=Object.values(c).map(v=>v[0]),xmax=Math.ceil(Math.max(...vals)*100+.5)/100,xs=v=>m.l+v/xmax*(W-m.l-m.r);
    el('text',{x:0,y:16,class:'ttl'},svg).textContent='Loss on the same train windows as augmentation is switched on (eval mode)';
    const xt=[];for(let v=0;v<=xmax+1e-9;v+=xmax>.06?.02:.01)xt.push(+v.toFixed(2));
    xt.forEach(t=>{el('line',{x1:xs(t),x2:xs(t),y1:m.t,y2:H-m.b,class:'grid'},svg);el('text',{x:xs(t),y:H-m.b+16,'text-anchor':'middle'},svg).textContent=t.toFixed(2)});
    el('text',{x:(m.l+W-m.r)/2,y:H-2,'text-anchor':'middle'},svg).textContent='cross-entropy loss per sample';
    [['clean','var(--accent)','clean train'],['full','var(--bad)','full augmentation']].forEach(([k,col,lab])=>{el('line',{x1:xs(c[k][0]),x2:xs(c[k][0]),y1:m.t,y2:H-m.b,stroke:col,'stroke-dasharray':'4 3','stroke-width':1.2},svg);el('text',{x:xs(c[k][0])+4,y:m.t+8,style:'fill:'+col},svg).textContent=lab});
    let y=m.t;
    groups.forEach(([gname,rows])=>{y+=GH;el('text',{x:0,y:y-8,class:'ttl',style:'font-size:11.5px'},svg).textContent=gname;
      rows.forEach(([k,lab])=>{const v=c[k];if(!v)return;const cy=y+RH/2,ref=k==='dev'||k==='clean',col=k.startsWith('only')?'var(--v4)':k.startsWith('drop')?'var(--gau)':(k==='dev'?'var(--fg)':'var(--accent)');
        el('text',{x:m.l-10,y:cy+4,'text-anchor':'end',class:'lbl',style:'font-size:11.5px;font-family:var(--f-body)'},svg).textContent=lab;
        if(!ref)el('line',{x1:xs(c.clean[0]),x2:xs(v[0]),y1:cy,y2:cy,stroke:col,'stroke-width':2,'stroke-opacity':.45,'stroke-linecap':'round'},svg);
        el('circle',{cx:xs(v[0]),cy,r:5,fill:col,stroke:'var(--surface)','stroke-width':2},svg);
        el('text',{x:Math.max(xs(v[0]),xs(c.clean[0]))+10,y:cy+4,class:'lbl'},svg).textContent=v[0].toFixed(4)+(ref?'':`  ×${(v[0]/c.clean[0]).toFixed(1)}`);
        const hit=el('rect',{x:0,y:y,width:W,height:RH,fill:'transparent'},svg),s=k.split('_').slice(1).join('_'),f=fired[s];
        hit.addEventListener('mousemove',e=>showTip(e,`${lab}<br>loss ${v[0].toFixed(5)} ± ${v[1].toFixed(5)} (n ${k==='dev'?1095:k==='clean'?3000:6000})${v[2]!=null?`<br>applies to ${Math.round(v[2]*100)}% of windows here`:''}${f?`<br>fires on ${Math.round(f[1]*100)}% of windows in training`:''}`));hit.addEventListener('mouseleave',hideTip);
        y+=RH})});
  }
  function snr(){
    const a=A[cur],svg=document.getElementById('c-augsnr'),W=480,H=300,m={l:46,r:10,t:30,b:44};svg.innerHTML='';
    const B=a.snr,n=B.length,bw=(W-m.l-m.r)/n,ymax=Math.ceil(Math.max(...B.map(b=>b[2]))*100+.5)/100,ys=v=>m.t+(1-v/ymax)*(H-m.t-m.b),yt=[];for(let v=0;v<=ymax+1e-9;v+=ymax>.06?.02:.01)yt.push(+v.toFixed(2));
    axes(svg,W,H,m,()=>0,ys,[],yt,'',null,'Mean loss per training window, by onset SNR',()=>'',t=>t.toFixed(2));
    const cl=a.c.clean[0];el('line',{x1:m.l,x2:W-m.r,y1:ys(cl),y2:ys(cl),stroke:'var(--accent)','stroke-dasharray':'4 3'},svg);el('text',{x:W-m.r,y:ys(cl)-4,'text-anchor':'end',style:'fill:var(--accent)'},svg).textContent='clean train';
    B.forEach(([lab,cnt,mean,med,share],i)=>{const x=m.l+i*bw+3,w=bw-6,first=i===0;
      const r=el('rect',{x,y:ys(mean),width:w,height:ys(0)-ys(mean),rx:3,fill:first?'var(--pn)':'var(--v4)','fill-opacity':first?.55:.25+.6*Math.min(1,mean/ymax)},svg);
      r.addEventListener('mousemove',e=>showTip(e,`${first?'no su onset':lab+' dB'}: ${cnt} windows<br>mean loss ${mean.toFixed(4)}, median ${med.toFixed(4)}<br>${Math.round(share*100)}% of the extra loss`));r.addEventListener('mouseleave',hideTip);
      el('text',{x:x+w/2,y:ys(mean)-5,'text-anchor':'middle',class:'lbl'},svg).textContent=Math.round(share*100)+'%';
      el('text',{x:x+w/2,y:H-m.b+14,'text-anchor':'middle'},svg).textContent=first?'no su':lab;
      el('text',{x:x+w/2,y:H-m.b+26,'text-anchor':'middle',style:'font-size:9px'},svg).textContent='n '+cnt});
    el('text',{x:(m.l+W-m.r)/2,y:H-2,'text-anchor':'middle'},svg).textContent='onset SNR after augmentation (dB)';
  }
  function fired(){
    const a=A[cur],svg=document.getElementById('c-augfired'),W=480,H=300,m={l:150,r:20,t:30,b:36};svg.innerHTML='';
    const F=a.fired.filter(f=>f[0]!=='PolarityGain').sort((p,q)=>q[2]-p[2]),xmax=Math.ceil(Math.max(...F.map(f=>Math.max(f[2],f[3])))*100+.5)/100,xs=v=>m.l+v/xmax*(W-m.l-m.r),rh=(H-m.t-m.b)/F.length,xt=[];
    for(let v=0;v<=xmax+1e-9;v+=xmax>.06?.02:.01)xt.push(+v.toFixed(2));
    axes(svg,W,H,m,xs,()=>0,xt,[],'mean loss per window',null,'Windows where a step fired vs did not',t=>t.toFixed(2),()=>'');
    F.forEach(([k,share,on,off],i)=>{const cy=m.t+rh*(i+.5);
      el('text',{x:m.l-8,y:cy+4,'text-anchor':'end',class:'lbl',style:'font-family:var(--f-body)'},svg).textContent=`${k} · ${Math.round(share*100)}%`;
      el('line',{x1:xs(off),x2:xs(on),y1:cy,y2:cy,stroke:'var(--v4)','stroke-width':2,'stroke-opacity':.4},svg);
      el('circle',{cx:xs(off),cy,r:4.5,fill:'var(--surface)',stroke:'var(--v4)','stroke-width':1.8},svg);
      const d=el('circle',{cx:xs(on),cy,r:5,fill:'var(--v4)',stroke:'var(--surface)','stroke-width':1.5},svg);
      const hit=el('rect',{x:0,y:cy-rh/2,width:W,height:rh,fill:'transparent'},svg);hit.addEventListener('mousemove',e=>showTip(e,`${k}: fires on ${Math.round(share*100)}% of windows<br>fired ${on.toFixed(4)} · not fired ${off.toFixed(4)}`));hit.addEventListener('mouseleave',hideTip)});
  }
  function keys(){const c=A[cur].c,f=v=>v.toFixed(4);document.getElementById('ag-dev').textContent=f(c.dev[0]);document.getElementById('ag-clean').textContent=f(c.clean[0]);
    document.getElementById('ag-cleanrel').textContent=`${Math.round((1-c.clean[0]/c.dev[0])*100)}% below dev: not overfitting.`;document.getElementById('ag-full').textContent=f(c.full[0]);
    document.getElementById('ag-fullx').textContent=(c.full[0]/c.clean[0]).toFixed(1)+'×';document.getElementById('ag-tm').textContent=f(c.full_trainmode[0])}
  function draw(){keys();ladder();snr();fired()}
  draw();
})();

/* ============ Marine 7 Oct, item 2: batch size and learning rate ============ */
(function(){
  const B=__BATCH__,C=['var(--pn)','var(--gau)','var(--w03)','var(--w01)','var(--tri)'];B.forEach((b,i)=>b.col=C[i]);
  const shown=new Set(B.map(b=>b.run).filter(r=>r!=='v4s_bs128'));
  const chips=document.getElementById('batch-chips');
  B.forEach(b=>{const x=document.createElement('button');x.className='chip';x.innerHTML=`<i style="background:${b.col}"></i>${b.lab}${b.done?'':' (running)'}`;x.setAttribute('aria-pressed',shown.has(b.run));x.onclick=()=>{shown.has(b.run)?shown.delete(b.run):shown.add(b.run);x.setAttribute('aria-pressed',shown.has(b.run));curves()};chips.appendChild(x)});
  function curves(){const svg=document.getElementById('c-batch'),W=480,H=300,m={l:52,r:14,t:30,b:40};svg.innerHTML='';
    const xmax=Math.max(...B.map(b=>b.n)),lg=Math.log10,y0=.018,y1=.06,xs=v=>m.l+(v-1)/(xmax-1)*(W-m.l-m.r),ys=v=>m.t+(1-(lg(Math.min(Math.max(v,y0),y1))-lg(y0))/(lg(y1)-lg(y0)))*(H-m.t-m.b);
    axes(svg,W,H,m,xs,ys,[1,10,20,30,40,50,60,70,80].filter(t=>t<=xmax),[.02,.03,.04,.06],'epoch','dev loss (log)','Dev loss per epoch (raw)',t=>t,t=>t.toFixed(2));
    B.filter(b=>shown.has(b.run)).forEach(b=>{const p=b.rows.map(r=>[xs(r[0]),ys(r[2])]);el('path',{d:pathOf(p),fill:'none',stroke:b.col,'stroke-width':2,'stroke-linejoin':'round'},svg);
      if(b.best){const r=b.rows.find(r=>r[0]===b.best);el('circle',{cx:xs(r[0]),cy:ys(r[2]),r:4.5,fill:b.col,stroke:'var(--surface)','stroke-width':2},svg)}
      const L=b.rows[b.rows.length-1];el('text',{x:Math.min(xs(L[0])+4,W-m.r-2),y:ys(L[2])-6,'text-anchor':xs(L[0])>W-120?'end':'start',class:'lbl',style:'font-size:10px'},svg).textContent=b.lab.replace('batch ','b').replace(', lr ',' · ');
      const hit=el('path',{d:pathOf(p),fill:'none',stroke:'transparent','stroke-width':12},svg);
      hit.addEventListener('mousemove',e=>{const bx=svg.getBoundingClientRect(),ep=Math.round(1+((e.clientX-bx.left)/bx.width*W-m.l)/(W-m.l-m.r)*(xmax-1)),r=b.rows.find(r=>r[0]===ep)||L;showTip(e,`${b.lab}<br>epoch ${r[0]}: dev ${r[2].toFixed(4)} · train ${r[1].toFixed(4)}`)});hit.addEventListener('mouseleave',hideTip)})}
  function jumps(){const svg=document.getElementById('c-jumps'),W=480,H=300,m={l:128,r:70,t:30,b:40};svg.innerHTML='';
    const xs=v=>m.l+v/.45*(W-m.l-m.r),rh=(H-m.t-m.b)/B.length;
    axes(svg,W,H,m,xs,()=>0,[0,.1,.2,.3,.4],[],'share of epochs with a >10% dev-loss jump',null,'How jumpy is the dev curve?',t=>Math.round(t*100)+'%',()=>'');
    el('text',{x:W-4,y:m.t-4,'text-anchor':'end'},svg).textContent='recall';
    B.forEach((b,i)=>{const cy=m.t+rh*(i+.5),v=b.jumps[1]||0;
      el('text',{x:m.l-8,y:cy-1,'text-anchor':'end',class:'lbl',style:'font-family:var(--f-body)'},svg).textContent=b.lab.split(', ')[0];
      el('text',{x:m.l-8,y:cy+11,'text-anchor':'end',style:'font-size:10px'},svg).textContent=b.lab.split(', ')[1]+` · lr²/B ${b.noise}`;
      const r=el('rect',{x:m.l,y:cy-8,width:Math.max(xs(v)-m.l,2),height:16,rx:3,fill:b.col,'fill-opacity':b.done?.85:.4},svg);
      el('text',{x:xs(v)+6,y:cy+4,class:'lbl'},svg).textContent=Math.round(v*100)+'%';
      el('text',{x:W-4,y:cy+4,'text-anchor':'end',class:'lbl'},svg).textContent=b.op?b.op[1].toFixed(3):(b.done?'—':'running');
      r.addEventListener('mousemove',e=>showTip(e,`${b.lab}<br>${Math.round(v*100)}% of epochs jump >10%, mean |change| ${(b.jumps[0]*100).toFixed(1)}%<br>${b.n} epochs${b.best?', kept '+b.best:''}${b.done?'':' (still running)'}`));r.addEventListener('mouseleave',hideTip)})}
  document.getElementById('t-batch').innerHTML=B.map(b=>`<tr${b.run==='v4s_bs256_lr1e3'?' class="best"':''}><td><span style="color:${b.col}">●</span> ${b.lab}</td><td class="r">${b.noise.toFixed(2)}</td><td class="r">${b.n}${b.best?' ('+b.best+')':' (running)'}</td><td class="r">${Math.round(b.jumps[1]*100)}%</td><td class="r">${b.min_dev.toFixed(4)}</td>${b.op?`<td class="r">${b.op[1].toFixed(3)}</td><td class="r">${b.op[2].toFixed(1)}</td><td class="r">${Math.round(b.op[3]*100)}%</td><td class="r">${b.op[4].toFixed(2)}</td>`:'<td class="r muted" colspan="4">running</td>'}</tr>`).join('');
  document.getElementById('find-batch').innerHTML=__BATCHFIND__;
  curves();jumps();
})();

/* ============ Marine 7 Oct, item 4: time-stretch explorer ============ */
(function(){
  const T=__STR__,F=T.factors;let ti=0,si=0;const BASE=F.indexOf(1);
  const LUT=(()=>{const st=[[0,0,0,4],[.25,59,15,112],[.5,140,41,129],[.75,222,73,104],[1,252,253,191]],o=[];for(let i=0;i<256;i++){const v=i/255;let j=0;while(j<st.length-2&&v>st[j+1][0])j++;const a=st[j],b=st[j+1],f=(v-a[0])/(b[0]-a[0]);o.push([0,1,2].map(c=>Math.round(a[c+1]+f*(b[c+1]-a[c+1]))))}return o})();
  const dec=b=>{const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u};
  const cache={};const img=(t,k)=>{const key=t+'_'+k;if(cache[key])return cache[key];const tr=T.traces[t],[nf,nt]=tr.spec_shape,u=dec(tr.spec[k]),c=document.createElement('canvas');c.width=nt;c.height=nf;const cx=c.getContext('2d'),id=cx.createImageData(nt,nf);
    for(let f=0;f<nf;f++)for(let x=0;x<nt;x++){const v=LUT[u[f*nt+x]],o=((nf-1-f)*nt+x)*4;id.data[o]=v[0];id.data[o+1]=v[1];id.data[o+2]=v[2];id.data[o+3]=255}cx.putImageData(id,0,0);return cache[key]=c};
  function fit(c,h){const r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=h*d;const x=c.getContext('2d');x.setTransform(d,0,0,d,0,0);return [x,r.width]}
  const lab=k=>F[k]===1?'original':`s ${F[k]}`+(F[k]<1?' (compressed)':' (stretched)');
  const col=k=>F[k]===1?css('--gau'):F[k]<1?css('--v4'):css('--tri');
  function drawSpec(id,k){const c=document.getElementById(id),[x,w]=fit(c,190),tr=T.traces[ti],L=40,B=22,hh=190-B-6;x.clearRect(0,0,w,190);x.imageSmoothingEnabled=false;x.drawImage(img(ti,k),L,4,w-L-4,hh);
    x.fillStyle=css('--muted');x.font='10px '+css('--f-mono');x.textAlign='right';[5,10,15,20].forEach(f=>{const y=4+hh*(1-(f-1)/19);x.fillText(f+' Hz',L-4,y+3)});
    const t0=-tr.onset_s,dur=tr.n/100;x.textAlign='center';[-20,-10,0,10,20,30,40].forEach(t=>{const px=L+(t-t0)/dur*(w-L-4);if(px>=L&&px<=w-4)x.fillText(t+' s',px,190-6)});
    const ox=L+tr.onset_s/dur*(w-L-4);x.strokeStyle='#5cc2ad';x.setLineDash([4,3]);x.beginPath();x.moveTo(ox,4);x.lineTo(ox,4+hh);x.stroke();x.setLineDash([])}
  function drawWave(){const c=document.getElementById('st-wave'),h=230,[x,w]=fit(c,h),tr=T.traces[ti],L=96,top=8,B=22,rowH=(h-top-B)/2,n=tr.n,xs=i=>L+i/n*(w-L-4);x.clearRect(0,0,w,h);
    const rows=[[tr.wave[BASE],'original',css('--gau'),tr.stats[BASE]],[tr.wave[si],lab(si).split(' (')[0],col(si),tr.stats[si]]];
    let sc=0;rows.forEach(([a])=>{for(let i=0;i<n;i++)sc=Math.max(sc,Math.abs(a[i]))});
    rows.forEach(([a,lb,cl,st],r)=>{const mid=top+rowH*(r+.5),amp=rowH/2*.92/sc;
      const dx=xs(tr.onset_s*100),de=xs(Math.min(n-1,(tr.onset_s+st.dur)*100));x.fillStyle=cl;x.globalAlpha=.1;x.fillRect(dx,mid-rowH/2+2,de-dx,rowH-4);x.globalAlpha=1;
      x.strokeStyle=cl;x.lineWidth=.6;x.beginPath();for(let i=0;i<n;i++){const px=xs(i),py=mid-a[i]*amp;i?x.lineTo(px,py):x.moveTo(px,py)}x.stroke();
      x.fillStyle=css('--fg');x.font='600 11px '+css('--f-body');x.textAlign='left';x.fillText(lb,4,mid-2);x.fillStyle=css('--muted');x.font='10px '+css('--f-mono');x.fillText(`${st.dom.toFixed(1)} Hz · ${st.dur.toFixed(1)} s`,4,mid+11)});
    const ox=xs(tr.onset_s*100);x.strokeStyle=css('--bad');x.lineWidth=1;x.beginPath();x.moveTo(ox,top);x.lineTo(ox,top+2*rowH);x.stroke();
    x.fillStyle=css('--muted');x.font='10px '+css('--f-mono');x.textAlign='center';[-20,-10,0,10,20,30,40].forEach(t=>{const px=xs(tr.onset_s*100+t*100);if(px>=L&&px<=w-4)x.fillText(t+' s',px,h-6)})}
  function drawPsd(){const svg=document.getElementById('c-st-psd'),W=480,H=260,m={l:50,r:14,t:30,b:40},tr=T.traces[ti],f=tr.psd_f,all=tr.psd.flat(),lo=Math.floor(Math.min(...all)/10)*10,hi=Math.ceil(Math.max(...all)/10)*10;
    svg.innerHTML='';const xs=v=>m.l+(v-1)/19*(W-m.l-m.r),ys=v=>m.t+(1-(v-lo)/(hi-lo))*(H-m.t-m.b),yt=[];for(let v=lo;v<=hi;v+=20)yt.push(v);
    axes(svg,W,H,m,xs,ys,[1,5,10,15,20],yt,'frequency (Hz)','power (dB)','Spectrum of the 10 s after the onset',t=>t,t=>t);
    F.forEach((s,k)=>{const on=k===si||k===BASE;el('path',{d:pathOf(f.map((v,i)=>[xs(v),ys(tr.psd[k][i])])),fill:'none',stroke:col(k),'stroke-width':on?2.4:1,'stroke-opacity':on?1:.35},svg)});
    [BASE,si].filter((k,i)=>i===0||k!==BASE).forEach((k,i)=>{const y=m.t+10+i*14;el('line',{x1:W-150,x2:W-130,y1:y,y2:y,stroke:col(k),'stroke-width':2},svg);el('text',{x:W-125,y:y+4},svg).textContent=lab(k).split(' (')[0]+` · peak ${tr.stats[k].dom.toFixed(1)} Hz`})}
  function drawDF(){const svg=document.getElementById('c-st-df'),W=480,H=260,m={l:50,r:14,t:30,b:40};svg.innerHTML='';const lg=Math.log10,xs=v=>m.l+(lg(v)-lg(1))/(lg(30)-lg(1))*(W-m.l-m.r),ys=v=>m.t+(1-(lg(v)-lg(1))/(lg(20)-lg(1)))*(H-m.t-m.b);
    axes(svg,W,H,m,xs,ys,[1,2,5,10,20,30],[1,2,5,10,20],'signal duration, 5–95% energy (s)','dominant frequency (Hz)','Stretch moves duration and frequency together',t=>t,t=>t);
    T.traces.forEach((tr,t)=>{const pts=tr.stats.map(s=>[xs(s.dur),ys(s.dom)]);el('path',{d:pathOf(pts),fill:'none',stroke:t===ti?css('--fg'):css('--muted'),'stroke-width':t===ti?1.6:1,'stroke-opacity':t===ti?.8:.35,'stroke-dasharray':'3 3'},svg);
      tr.stats.forEach((s,k)=>{const c=el('circle',{cx:xs(s.dur),cy:ys(s.dom),r:t===ti?(k===si?7:5):3.5,fill:k===BASE?'var(--surface)':col(k),stroke:col(k),'stroke-width':2,opacity:t===ti?1:.4},svg);
        c.addEventListener('mousemove',e=>showTip(e,`${tr.name}, ${lab(k)}<br>${s.dom.toFixed(1)} Hz · ${s.dur.toFixed(1)} s · SNR ${s.snr.toFixed(0)} dB`));c.addEventListener('mouseleave',hideTip)});
      if(t===ti){const s=tr.stats[0];el('text',{x:xs(s.dur)+8,y:ys(s.dom)+4,class:'lbl'},svg).textContent=tr.name}});
    el('text',{x:W-m.r,y:H-m.b-6,'text-anchor':'end'},svg).textContent='dashed: one trace across s 0.5 → 1.4'}
  function draw(){drawWave();drawSpec('st-s0',BASE);drawSpec('st-s1',si);document.getElementById('st-s1lab').textContent=si===BASE?'Original again (pick a stretch)':`Stretched spectrogram, ${lab(si)}, same colour scale`;drawPsd();drawDF()}
  const trB=document.getElementById('st-tr');T.traces.forEach((tr,i)=>{const b=document.createElement('button');b.className='b';b.textContent=`${tr.name} · ${tr.volcano}`;b.setAttribute('aria-pressed',i===ti);b.onclick=()=>{ti=i;[...trB.children].forEach((x,j)=>x.setAttribute('aria-pressed',j===i));draw()};trB.appendChild(b)});
  const sB=document.getElementById('st-s');F.forEach((s,i)=>{if(i===BASE)return;const b=document.createElement('button');b.className='b';b.textContent=lab(i);b.setAttribute('aria-pressed',i===si);b.onclick=()=>{si=i;[...sB.querySelectorAll('button')].forEach(x=>x.setAttribute('aria-pressed',x===b));draw()};sB.appendChild(b)});
  draw();let rt;addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(draw,150)});
  // training mix by dominant frequency
  const M=T.mix,svg=document.getElementById('c-st-mix'),W=480,H=290,m={l:44,r:10,t:30,b:44},n=M.edges.length,gw=(W-m.l-m.r)/n,ymax=.45,ys=v=>m.t+(1-v/ymax)*(H-m.t-m.b);
  axes(svg,W,H,m,()=>0,ys,[],[0,.1,.2,.3,.4],'',null,'Onset windows by dominant frequency',()=>'',t=>Math.round(t*100)+'%');
  M.edges.forEach((e,i)=>{const x0=m.l+i*gw;[[M.before[i],'var(--pn)','without stretch'],[M.after[i],'var(--tri)','with stretch']].forEach(([v,c,lb],j)=>{const x=x0+4+j*(gw-8)/2,w=(gw-8)/2-2;
      const r=el('rect',{x,y:ys(v),width:w,height:ys(0)-ys(v),rx:3,fill:c,'fill-opacity':.85},svg);r.addEventListener('mousemove',ev=>showTip(ev,`${e} Hz, ${lb}: ${(v*100).toFixed(1)}%`));r.addEventListener('mouseleave',hideTip)});
    const d=M.after[i]-M.before[i];el('text',{x:x0+gw/2,y:ys(Math.max(M.before[i],M.after[i]))-5,'text-anchor':'middle',class:'lbl',style:'font-size:10px'},svg).textContent=(d>=0?'+':'−')+Math.abs(d*100).toFixed(1);
    el('text',{x:x0+gw/2,y:H-m.b+14,'text-anchor':'middle'},svg).textContent=e});
  el('text',{x:(m.l+W-m.r)/2,y:H-16,'text-anchor':'middle'},svg).textContent='dominant frequency (Hz) · label: change in points';
  [['var(--pn)','without stretch'],['var(--tri)','with stretch']].forEach(([c,t],i)=>{const x=W-150,y=m.t+6+i*15;el('rect',{x,y:y-8,width:12,height:10,rx:2,fill:c},svg);el('text',{x:x+18,y},svg).textContent=t});
  const pc=v=>(v*100).toFixed(1)+'%';
  document.getElementById('st-hf').innerHTML=`${pc(M.hf_before)} <small>→ ${pc(M.hf_after)}</small>`;document.getElementById('st-vhf').innerHTML=`${pc(M.vhf_before)} <small>→ ${pc(M.vhf_after)}</small>`;
})();

/* ============ Marine 7 Oct, item 5: retrain results ============ */
(function(){
  const R=__RT__,K={baseline:['v4 baseline','var(--pn)'],tilt:['spectral tilt','var(--v4)'],hfos:['oversample > 8 Hz','var(--gau)'],both:['tilt + oversample','var(--w01)'],stretch:['time stretch','var(--tri)']},kinds=Object.keys(K).filter(k=>R.some(r=>r.kind===k));
  const svg=document.getElementById('c-rt'),W=480,H=300,m={l:130,r:20,t:30,b:40},x0=.72,x1=.88,xs=v=>m.l+(v-x0)/(x1-x0)*(W-m.l-m.r),rh=(H-m.t-m.b)/kinds.length;
  axes(svg,W,H,m,xs,()=>0,[.72,.76,.8,.84,.88],[],'dev recall at ≤ 3 noise false picks / h',null,'Recall at matched false picks',t=>t.toFixed(2),()=>'');
  const bs=R.filter(r=>r.kind==='baseline'&&r.op).map(r=>r.op[1]);
  if(bs.length)el('rect',{x:xs(Math.min(...bs)),y:m.t,width:Math.max(xs(Math.max(...bs))-xs(Math.min(...bs)),2),height:H-m.t-m.b,fill:'var(--pn)',opacity:.14},svg);
  kinds.forEach((k,i)=>{const cy=m.t+rh*(i+.5),[lab,c]=K[k];el('text',{x:m.l-10,y:cy+4,'text-anchor':'end',class:'lbl',style:'font-family:var(--f-body)'},svg).textContent=lab;
    R.filter(r=>r.kind===k).forEach(r=>{if(!r.op){el('text',{x:xs(.8),y:cy+4+(r.seed?10:-4),'text-anchor':'middle',style:'font-size:10px'},svg).textContent=`seed ${r.seed} running`;return}
      const cyy=cy+(r.seed?6:-6),d=el('circle',{cx:xs(r.op[1]),cy:cyy,r:6,fill:r.seed?'var(--surface)':c,stroke:c,'stroke-width':2},svg);
      el('text',{x:xs(r.op[1])+(r.seed?10:-10),y:cyy+4,'text-anchor':r.seed?'start':'end',style:'font-size:10px'},svg).textContent=r.op[1].toFixed(3);
      d.addEventListener('mousemove',e=>showTip(e,`${lab}, seed ${r.seed}<br>recall ${r.op[1].toFixed(3)} at thr ${r.op[0]}<br>${r.op[2].toFixed(1)} FP/h · eq ${Math.round(r.op[3]*100)}% · MAE ${r.op[4].toFixed(2)} s<br>kept epoch ${r.best} of ${r.n}`));d.addEventListener('mouseleave',hideTip)})});
  // train vs dev loss at the kept epoch
  const g=document.getElementById('c-rtgap'),gm={l:56,r:16,t:30,b:40},gx0=.0190,gx1=.0220,gy0=.036,gy1=.050,gx=v=>gm.l+(v-gx0)/(gx1-gx0)*(W-gm.l-gm.r),gy=v=>gm.t+(1-(v-gy0)/(gy1-gy0))*(H-gm.t-gm.b);
  axes(g,W,H,gm,gx,gy,[.019,.020,.021,.022],[.036,.040,.044,.048],'dev loss at kept epoch','train loss (augmented)','Train vs dev loss, kept epoch',t=>t.toFixed(3),t=>t.toFixed(3));
  el('line',{x1:gx(gx0),y1:gy(2*gx0),x2:gx(gy1/2),y2:gy(gy1),stroke:'var(--muted)','stroke-dasharray':'4 3'},g);el('text',{x:gx(gy1/2)-4,y:gy(gy1)+12,'text-anchor':'end'},g).textContent='train = 2 × dev';
  R.forEach(r=>{const c=K[r.kind][1],d=el('circle',{cx:gx(r.dv),cy:gy(r.tr),r:6,fill:r.seed?'var(--surface)':c,stroke:c,'stroke-width':2},g);
    d.addEventListener('mousemove',e=>showTip(e,`${K[r.kind][0]}, seed ${r.seed}${r.done?'':' (running, last epoch)'}<br>train ${r.tr.toFixed(4)} · dev ${r.dv.toFixed(4)} · ratio ${(r.tr/r.dv).toFixed(2)}`));d.addEventListener('mouseleave',hideTip)});
  const lg=document.createElement('div');lg.className='legend';lg.style.marginTop='6px';lg.innerHTML=kinds.map(k=>`<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${K[k][1]}"/></svg>${K[k][0]}</span>`).join('')+'<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.8"/></svg>seed 1</span>';g.parentNode.appendChild(lg);
})();
