const data=__MEASUREMENTS__;
const get=id=>document.getElementById(id);
function duration(hours){
 if(hours<1/60)return (hours*3600).toFixed(1)+' s';
 if(hours<1)return (hours*60).toFixed(1)+' min';
 return hours.toLocaleString('en-US',{maximumFractionDigits:2})+' h';
}
function forecast(){
 const controls=Array.from(document.querySelectorAll('.controls input'));
 if(controls.some(x=>!x.checkValidity()||x.value==='')){
    ['single','total','speed','memory'].forEach(id=>get(id).textContent='—');
    get('basis').textContent="Enter a valid positive value for each field.";
    get("motion").textContent="";return;
 }
 const source=data[get('dataset').value],n=Number(get('workers').value);
 const width=n===50?64:n===1000?1024:n;
 const row=source.rows.find(r=>r.width===width);
 const ms=row[get('stat').value],hz=Number(get('hz').value),minutes=Number(get('minutes').value);
 const runs=Number(get('replicates').value);
 const times=minutes/60*hz*runs;
 let note='Movement timing was not measured at this active population.';
 if(source.gpu[n]){
    const gpu=duration(source.gpu[n]*times);
    const cpu=source.cpu[n]?(' and '+duration(source.cpu[n]*times)+' on CPU'):'';
    const layout=n===1000?'sixteen 64-column batches':n===50?'paired FP32 loads':'the fused kernel';
    note='For all trials, the short steering test projects to '+gpu+' on GPU with '+layout+cpu+'. This separate estimate uses mean per-step wall time with sensing and movement, independent of the timing statistic above. It excludes social interactions, learning and rendering.';
 }
 get('motion').textContent=note;
 const hours=minutes/60*hz*ms/1000;
 get('single').textContent=duration(hours);
 get('total').textContent=duration(hours*Number(get('replicates').value));
 const speed=1000/(ms*hz);
 get('speed').textContent=speed.toFixed(speed<0.1?3:2)+'×';
 get('memory').textContent=Math.ceil((source.csr+12*width*source.neurons)/1048576).toLocaleString('en-US')+' MiB';
 get('basis').textContent=ms.toFixed(2)+' ms per population update at '+width+' columns using '+(row.method==='row'?'row-major cuSPARSE.':'the fused CUDA kernel.')+(width>n?' This assumes '+(width-n)+' padded columns.':'');
}
document.querySelectorAll('.controls input,.controls select').forEach(el=>el.addEventListener('input',forecast));
document.querySelectorAll('button[data-preset]').forEach(el=>el.addEventListener('click',()=>{
 const values=el.dataset.preset.split(',');
 ['workers','hz','minutes','replicates'].forEach((id,i)=>get(id).value=values[i]);
 forecast();
}));
forecast();
const size=window.matchMedia('(max-width:980px)');
const menu=document.querySelector('details');
function adapt(){menu.open=!size.matches;}
size.addEventListener('change',adapt);
adapt();
const anchors=Array.from(document.querySelectorAll('aside a'));
anchors.forEach(a=>a.addEventListener('click',()=>{if(size.matches)menu.open=false;}));
if('IntersectionObserver' in window){
 const watch=new IntersectionObserver(entries=>{
   for(const e of entries) if(e.isIntersecting){
     anchors.forEach(a=>a.classList.toggle('current',a.hash==='#'+e.target.id));
   }
 },{rootMargin:'-10% 0px -70% 0px'});
 document.querySelectorAll('main article[id],#calculator').forEach(el=>watch.observe(el));
}
