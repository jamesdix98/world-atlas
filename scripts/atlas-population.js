// World Atlas — Population Plans v1. Foundry VTT 14.
// GM-only draft rendering. Native documents are created only on confirmation.
// Requires the existing Atlas Builder and Explorer modules.
import { atlasBuilder } from "./atlas-builder.js";
const ID="world-atlas", PATH="modules/world-atlas/src/pagurath-settlements.json";
const FT=5280;
let atlas,layer,art,data,panel,frame=null,enabled=true,selected="",generation=0,levelTimer=null;
const finite=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite);
const overlap=(a,b)=>a.l<=b.r&&a.r>=b.l&&a.t<=b.b&&a.b>=b.t;
const bbox=p=>({l:Math.min(...p.map(q=>q[0])),t:Math.min(...p.map(q=>q[1])),r:Math.max(...p.map(q=>q[0])),b:Math.max(...p.map(q=>q[1]))});
const notify=(msg,kind="warn")=>ui.notifications[kind](msg);
function ctx(){return game.user?.isGM?atlasBuilder.context():null;}
function projection(c){
  const {l,t,r,b}=c.map,W=r-l,H=b-t;
  return {W,H,point:(uv,shift=0)=>[l+uv[0]*W+shift,t+uv[1]*H],
    bounds:(a,shift=0)=>({l:l+a[0]*W+shift,t:t+a[1]*H,r:l+a[2]*W+shift,b:t+a[3]*H})};
}
function valid(payload,c){
  if(payload?.version!==1||payload.coordinate_space!=="elevation_raster_uv_top_left"||
    !finite(payload.world_scale_mi)||!Array.isArray(payload.settlements))throw Error("Unrecognised population plan.");
  const p=projection(c),d=canvas.scene.grid.distance/c.s;
  const scale=[p.W*d/FT,p.H*d/FT];
  if(scale.some((v,i)=>Math.abs(v/payload.world_scale_mi[i]-1)>.02))
    throw Error("Map scale does not match the settlement plan. Verify the World scene dimensions and grid.");
  if(payload.settlements.some(s=>!finite(s.uv)||!Array.isArray(s.bounds_uv)||s.bounds_uv.length!==4||!s.bounds_uv.every(Number.isFinite)||!Array.isArray(s.buildings)||!Array.isArray(s.local_roads)||s.buildings.some(b=>!Array.isArray(b.polygon_uv)||b.polygon_uv.length<4||!b.polygon_uv.every(finite))))
    throw Error("Malformed settlement geometry.");
  return payload;
}
function schedule(){
  if(frame!==null)return;
  frame=requestAnimationFrame(()=>{frame=null;try{draw();}catch(e){console.error("World Atlas Population draw",e);}});
}
function nativeBuilt(scene){
  return new Set((scene.drawings?.contents??[]).filter(d=>atlasBuilder.onLevel(d,scene)).map(d=>d.getFlag(ID,"population")?.buildingId).filter(Boolean));
}
function draw(){
  const c=ctx();
  if(!layer||layer.destroyed)return;
  layer.visible=!!(enabled&&data&&c);
  art.clear();if(!layer.visible)return;
  const {b,s,ox,oy}=c,p=projection(c),view={l:b.left,t:b.top,r:b.right,b:b.bottom};
  layer.position.set(ox,oy);
  const px=1/b.scale,detail=s*b.scale>=.72,roofDetail=s*b.scale>=3;
  const built=detail?nativeBuilt(c.scene):new Set();
  function poly(points,fill,alpha=.9,stroke=0x4a382a,width=px*.45){
    art.lineStyle(width,stroke,alpha);art.beginFill(fill,alpha);
    art.drawPolygon(points.flatMap(q=>[q[0]-ox,q[1]-oy]));art.endFill();
  }
  function road(points,width,col=0xe3c98d,alpha=.82){
    if(points.length<2)return;
    art.lineStyle(width,col,alpha);
    points.forEach((q,i)=>i?art.lineTo(q[0]-ox,q[1]-oy):art.moveTo(q[0]-ox,q[1]-oy));
  }
  // The atlas wraps its equirectangular raster. Only visual plans can repeat;
  // native collision documents remain on the canonical copy.
  const wrap=Math.abs(c.map.l)<.01&&Math.abs(p.W-c.scene.dimensions.width)<.5;
  const near=Math.round(((b.left+b.right)/2-(c.map.l+c.map.r)/2)/p.W);
  const shifts=wrap?[near-1,near,near+1].map(i=>i*p.W):[0];
  for(const shift of shifts){
    for(const site of data.settlements){
      const anchor=p.point(site.uv,shift),sb=p.bounds(site.bounds_uv,shift);
      const pad=12*px+80*s;
      if(!overlap({l:sb.l-pad,t:sb.t-pad,r:sb.r+pad,b:sb.b+pad},view)&&!overlap({l:anchor[0]-pad,t:anchor[1]-pad,r:anchor[0]+pad,b:anchor[1]+pad},view))continue;
      if(!detail||!site.buildings.length){
        const r=(site.size_class==="capital"?5:site.size_class==="city"?4:2.7)*px;
        art.lineStyle(px,0x302518,.9);art.beginFill(site.restricted?0xe6a4b8:site.offshore?0x80dce4:0xffdfa3,.94);
        art.drawCircle(anchor[0]-ox,anchor[1]-oy,r);art.endFill();continue;
      }
      const project=points=>points.map(q=>p.point(q,shift));
      for(const r of site.local_roads){const points=project(r.points);if(overlap(bbox(points),view))road(points,Math.max(px*.65,(r.width_ft??15)/5*s));}
      if(site.id===data.capital?.site_id){
        const cap=data.capital;
        road(project(cap.canal_cut_uv),cap.canal_width_ft/5*s,0x23596c,.9);
        for(const y of cap.yards??[]){
          const a=project(y.footprint_uv);if(!overlap(bbox(a),view))continue;
          poly(a,0xc5a879,.86);poly(project(y.proposed_basin_uv),0x23596c,.93,0x8ec8cc);
        }
        for(const br of cap.promenade_bridges??[]){const a=project(br.deck_polygon_uv);if(overlap(bbox(a),view))poly(a,0xffd899,.95);}
        for(const br of cap.bridges??[])road(project(br.points),Math.max(px,30/5*s),0xffdda1,.95);
      }
      for(const building of site.buildings){
        if(built.has(building.id)&&shift===0)continue;
        const points=project(building.polygon_uv);
        if(!overlap(bbox(points),view))continue;
        const col=building.use?.includes("workshop")?0x995d3c:building.status==="proposed_infill_concept"?0xbb8657:0xcdb18a;
        poly(points,col,.93,0x584031,roofDetail?Math.max(.17*s,px*.45):px*.35);
        if(roofDetail&&points.length>=4){
          const a=[(points[0][0]+points[3][0])/2,(points[0][1]+points[3][1])/2];
          const b=[(points[1][0]+points[2][0])/2,(points[1][1]+points[2][1])/2];
          road([a,b],Math.max(px*.4,.1*s),0x795940,.9);
        }
      }
    }
  }
}
function el(tag,text,attrs={}){
  const n=document.createElement(tag);if(text)n.textContent=text;
  Object.assign(n,attrs);return n;
}
function close(){panel?.remove();panel=null;}
function open(){
  if(!game.user?.isGM)return;
  if(panel){close();return;}
  if(!data)return notify("No population plan loaded. Copy pagurath-settlements.json to the module src folder, then reload World.");
  panel=el("section");Object.assign(panel.style,{position:"fixed",top:"106px",right:"325px",width:"340px",maxWidth:"48vw",zIndex:1000,padding:"12px",border:"1px solid #aa906e",borderRadius:"8px",background:"#22272a",color:"#eee",boxShadow:"0 4px 18px #0008",display:"grid",gap:"8px"});
  const header=el("header");header.style.display="flex";header.style.justifyContent="space-between";
  header.append(el("strong","World Atlas — Settlements"),el("button","×",{onclick:close,title:"Close"}));
  panel.append(header,el("div",data.settlements.length+" sites • "+data.summary.building_footprints+" draft footprints"));
  const search=el("input",null,{placeholder:"Filter settlements…",type:"search"}),pick=el("select");
  const info=el("div");info.style.fontSize="12px";info.style.lineHeight="1.35";
  const fill=()=>{
    pick.replaceChildren();
    const arr=data.settlements.filter(s=>(s.name+" "+s.kind).toLowerCase().includes(search.value.toLowerCase())).sort((a,b)=>a.name.localeCompare(b.name));
    for(const s of arr)pick.append(el("option",s.name+" · "+(s.size_class??s.kind),{value:s.id}));
    if(arr.some(s=>s.id===selected))pick.value=selected;
    else selected=pick.value;
    update();
  };
  function update(){
    selected=pick.value;const s=data.settlements.find(s=>s.id===selected);
    info.textContent=s?s.buildings.length+" planned buildings • "+s.status.replaceAll("_"," ")+(s.restricted?" • restricted":"")+(s.freshwater_status?" • freshwater: "+s.freshwater_status.replaceAll("_"," "):""):"No matching settlement";
  }
  search.oninput=fill;pick.onchange=update;
  selected=selected||data.capital?.site_id||data.settlements[0]?.id;
  const show=el("input",null,{type:"checkbox",checked:enabled});
  show.onchange=()=>{enabled=show.checked;schedule();};
  const label=el("label"," Show draft plans (GM only)");label.prepend(show);
  panel.append(search,pick,info,label,
    el("button","Centre on selected settlement",{onclick:()=>void centre().catch(e=>notify(e.message,"error"))}),
    el("button","Build footprint at viewport centre",{onclick:()=>void materialise().catch(e=>{console.error(e);notify(e.message,"error");})}),
    el("div","Zoom to tactical scale and centre the viewport on a roof. Creates a single editable ground-floor shell with an entrance. Undo through Atlas Builder. Canal and road art is conceptual, not excavated terrain."));
  document.body.append(panel);fill();
}
async function centre(){
  const c=ctx(),site=data?.settlements.find(s=>s.id===selected);if(!c||!site)return;
  const p=projection(c),a=p.bounds(site.bounds_uv),[x,y]=p.point(site.uv);
  const w=Math.max(30*c.s,a.r-a.l),h=Math.max(30*c.s,a.b-a.t);
  const scale=Math.min(1,Math.max(.000001,Math.min(window.innerWidth*.65/w,window.innerHeight*.65/h)));
  await canvas.animatePan({x,y,scale});
}
// An inward-rounded 5ft-cell rectangular shell from the screened footprint.
// The centre remains fixed and a 5ft entrance replaces one wall segment.
function shellGeometry(points,s){
  const a=points[0],b=points[1],d=points[3];
  const w0=Math.hypot(b[0]-a[0],b[1]-a[1]),h0=Math.hypot(d[0]-a[0],d[1]-a[1]);
  const ux=b[0]-a[0],uy=b[1]-a[1],vx=d[0]-a[0],vy=d[1]-a[1];
  if(!w0||!h0||Math.abs(ux*vx+uy*vy)/(w0*h0)>.01||Math.hypot(points[2][0]-b[0]-vx,points[2][1]-b[1]-vy)>.05*s)return null;
  const nx=Math.floor((w0-.01)/s),ny=Math.floor((h0-.01)/s);
  if(nx<2||ny<2)return null;
  const w=nx*s,h=ny*s,cx=(points[0][0]+points[2][0])/2,cy=(points[0][1]+points[2][1])/2;
  const theta=Math.atan2(b[1]-a[1],b[0]-a[0]),cos=Math.cos(theta),sin=Math.sin(theta);
  const x=Math.round(cx-w/2),y=Math.round(cy-h/2);
  const project=(u,v)=>[x+w/2+(u-w/2)*cos-(v-h/2)*sin,y+h/2+(u-w/2)*sin+(v-h/2)*cos];
  const door=Math.floor((nx-1)/2)*s;
  const edges=[[0,0,w,0,"wall"],[w,0,w,h,"wall"],[0,0,0,h,"wall"],[0,h,door,h,"wall"],[door,h,door+s,h,"door"],[door+s,h,w,h,"wall"]].filter(e=>e[0]!==e[2]||e[1]!==e[3]);
  return {x,y,w,h,nx,ny,theta,project,edges,points:[[0,0],[w,0],[w,h],[0,h]].map(q=>project(...q))};
}
async function materialise(){
  const c=ctx();if(!c||!data||!enabled||atlasBuilder.busy)return;
  if(c.seam||!c.tactical)return notify("Zoom to Atlas Builder tactical scale, away from the world seam.");
  const scene=c.scene,s=c.s,level=atlasBuilder.currentLevel(scene);
  if(scene.grid.type!==CONST.GRID_TYPES.SQUARE||scene.grid.distance!==5||(scene.levels?.size&&!level))return notify("Select a native level and use the square 5ft grid.");
  const site=data.settlements.find(q=>q.id===selected);
  if(!site)return notify("Select the settlement in the panel first.");
  const p=projection(c),cx=(c.b.left+c.b.right)/2,cy=(c.b.top+c.b.bottom)/2;
  const built=nativeBuilt(scene);
  let hit=null;
  for(const b of site.buildings){
    if(built.has(b.id))continue;
    const points=b.polygon_uv.map(q=>p.point(q));
    const a=points[0],u=[points[1][0]-a[0],points[1][1]-a[1]],v=[points[3][0]-a[0],points[3][1]-a[1]],q=[cx-a[0],cy-a[1]];
    const f=(q[0]*u[0]+q[1]*u[1])/(u[0]*u[0]+u[1]*u[1]),g=(q[0]*v[0]+q[1]*v[1])/(v[0]*v[0]+v[1]*v[1]);
    if(f>=0&&f<=1&&g>=0&&g<=1){hit={building:b,points};break;}
  }
  if(!hit)return notify("Centre the viewport inside an unbuilt roof of the selected settlement.");
  const b=hit.building,r=shellGeometry(hit.points,s);
  if(!r)return notify("This footprint is too small for a two-by-two 5ft shell. Use the Builder manually.");
  const bounds=bbox(r.points);
  if(!overlap(bounds,{l:c.map.l,t:c.map.t,r:c.map.r,b:c.map.b})||bounds.l<c.map.l||bounds.r>c.map.r||bounds.t<c.map.t||bounds.b>c.map.b)return notify("Footprint lies outside the native map.");
  // Respect the original measured plan and current scene. No excavation,
  // foundations or elevation edits are performed by this script.
  for(let row=0;row<=4;row++)for(let col=0;col<=4;col++){
    const [x,y]=r.project(r.w*col/4,r.h*row/4),z=atlas.getElevationAt(x,y,true),grade=atlas.getTerrainSlopeAt(x,y)?.grade;
    if(!Number.isFinite(z)||z<=0||!Number.isFinite(grade)||grade>8)return notify("This site needs terrain/foundation review (dry ground under 8% grade required for automatic building). Use the Builder manually after review.");
  }
  if(!game.worldAtlasIndex)return notify("Wait for the Atlas Explorer index to load.");
  if(game.worldAtlasIndex.query(bounds).rows.some(q=>["Wall","Drawing","Tile","Token"].includes(q.type)&&(!level||!q.levels?.length||q.levels.includes(level.id))))return notify("The footprint overlaps existing native construction or tokens.");
  if(!window.confirm("Create a ground-floor shell for "+site.name+" — "+(b.use??"building").replaceAll("_"," ")+" ("+r.nx*5+" × "+r.ny*5+" ft)? The draft roof is hidden on this level after building."))return;
  const levelData=level?{levels:[level.id]}:{},bottom=level?.elevation?.bottom,top=level?.elevation?.top;
  const elevation=Number.isFinite(bottom)?bottom:Number.isFinite(top)?Math.min(0,top-5):0;
  const name=site.name+" — "+(b.use??"building").replaceAll("_"," ")+" "+b.id.split("-").at(-1);
  const group=foundry.utils.randomID(),material=b.use?.includes("workshop")?"stone":"wood",population={siteId:site.id,buildingId:b.id,proposedStoreys:b.proposed_storeys??1,version:1};
  const flags=kind=>({[ID]:{builder:{kind,material,group,name},population,settlement:{id:site.id,name:site.name,version:1}}});
  const after=r.edges.map(([x,y,X,Y,kind])=>({type:"Wall",data:{_id:foundry.utils.randomID(),c:[...r.project(x,y),...r.project(X,Y)].map(Math.round),move:CONST.WALL_MOVEMENT_TYPES.NORMAL,sight:CONST.WALL_SENSE_TYPES.NORMAL,light:CONST.WALL_SENSE_TYPES.NORMAL,sound:CONST.WALL_SENSE_TYPES.NORMAL,door:kind==="door"?CONST.WALL_DOOR_TYPES.DOOR:CONST.WALL_DOOR_TYPES.NONE,ds:CONST.WALL_DOOR_STATES.CLOSED,dir:CONST.WALL_DIRECTIONS.BOTH,...levelData,flags:flags(kind)}}));
  const [gx,gy]=r.project(0,0),floorFlags=flags("floor");
  floorFlags[ID].localGrid={x:gx,y:gy,angle:r.theta,cell:s,cols:r.nx,rows:r.ny};
  after.push({type:"Drawing",data:{_id:foundry.utils.randomID(),name,author:game.user.id,x:r.x,y:r.y,rotation:((r.theta*180/Math.PI)%360+360)%360,elevation,...levelData,shape:{type:"r",width:r.w,height:r.h},fillType:0,fillAlpha:0,strokeAlpha:0,strokeWidth:1,hidden:false,flags:floorFlags}});
  await atlasBuilder.applyEdit(scene,[],after);schedule();
}
async function mount(a){
  const token=++generation;atlas=a;
  if(!game.user?.isGM||canvas.scene?.name!=="World")return;
  const c=ctx();if(!c)throw Error("Atlas Builder has not mounted.");
  const response=await fetch(PATH,{cache:"no-store"});if(!response.ok)throw Error("Missing "+PATH+" ("+response.status+")");
  const payload=await response.json();if(token!==generation)return;
  data=valid(payload,c);layer=new PIXI.Container();art=new PIXI.Graphics();layer.name="WorldAtlasPopulationDraft";layer.eventMode="none";layer.interactiveChildren=false;layer.addChild(art);
  const root=a.rootContainer;root.addChildAt(layer,root.getChildIndex(atlasBuilder.layer));
  schedule();let last=game.user.viewedLevel;
  levelTimer=setInterval(()=>{if(last!==game.user.viewedLevel){last=game.user.viewedLevel;schedule();}},300);
}
function teardown(){++generation;close();clearInterval(levelTimer);levelTimer=null;if(frame!==null)cancelAnimationFrame(frame);frame=null;if(layer&&!layer.destroyed)layer.destroy({children:true});layer=art=data=atlas=null;}
Hooks.on("worldAtlasMounted",a=>{teardown();void mount(a).catch(e=>{console.error("Population plan",e);notify(e.message,"warn");});});
Hooks.on("canvasTearDown",teardown);
Hooks.on("canvasPan",schedule);
for(const event of ["createDrawing","updateDrawing","deleteDrawing"])Hooks.on(event,d=>{if(d.parent?.id===canvas.scene?.id)schedule();});
Hooks.on("getSceneControlButtons",controls=>{
  if(!controls.tokens?.tools)return;
  const tools=controls.tokens.tools;
  tools.atlasPopulation={name:"atlasPopulation",title:"World Atlas — Settlement plans",icon:"fa-solid fa-city",button:true,visible:!!game.user?.isGM&&(!canvas.scene||canvas.scene.name==="World"),order:Math.max(0,...Object.values(tools).map(t=>Number(t.order)||0))+1,onChange:open};
});
export {projection,shellGeometry};
