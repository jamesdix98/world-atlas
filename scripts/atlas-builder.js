// World Atlas Builder — Foundry VTT v14

const ID = "world-atlas";
const TACTICAL_PX = 15;
const MAX_CELLS = 64;

const colours = {
  wood: { floor: 0x98734c, joint: 0x59412f, wall: 0xb18a5e },
  stone: { floor: 0x8f8979, joint: 0x575750, wall: 0xb9b4a0 }
};

const docs = (scene, type) =>
  (type === "Wall" ? scene.walls : scene.drawings)?.contents ?? [];

const flag = doc => doc.getFlag(ID, "builder");

const same = (a, b) => a.x === b.x && a.y === b.y;

const rect = (a, b) => ({
  x: Math.min(a.x, b.x),
  y: Math.min(a.y, b.y),
  w: Math.abs(a.x - b.x),
  h: Math.abs(a.y - b.y)
});

function wallData(a, b, kind, material, group) {
  const window = kind === "window";

  return {
    c: [a.x, a.y, b.x, b.y],
    move: CONST.WALL_MOVEMENT_TYPES.NORMAL,
    sight: window
      ? CONST.WALL_SENSE_TYPES.NONE
      : CONST.WALL_SENSE_TYPES.NORMAL,
    light: window
      ? CONST.WALL_SENSE_TYPES.NONE
      : CONST.WALL_SENSE_TYPES.NORMAL,
    sound: CONST.WALL_SENSE_TYPES.NORMAL,
    door: kind === "door"
      ? CONST.WALL_DOOR_TYPES.DOOR
      : CONST.WALL_DOOR_TYPES.NONE,
    ds: CONST.WALL_DOOR_STATES.CLOSED,
    dir: CONST.WALL_DIRECTIONS.BOTH,
    flags: {
      [ID]: {
        builder: { kind, material, group }
      }
    }
  };
}

function overlaps(a, b) {
  const [x, y, x2, y2] = a;
  const dx = x2 - x;
  const dy = y2 - y;
  const length = Math.hypot(dx, dy);

  if (!length) return false;

  const project = (px, py) =>
    ((px - x) * dx + (py - y) * dy) / length;

  const distance = (px, py) =>
    Math.abs((px - x) * dy - (py - y) * dx) / length;

  if (
    distance(b[0], b[1]) > 0.1 ||
    distance(b[2], b[3]) > 0.1
  ) return false;

  const p = project(b[0], b[1]);
  const q = project(b[2], b[3]);

  return Math.min(length, Math.max(p, q))
    - Math.max(0, Math.min(p, q)) > 0.1;
}

function roomWalls(r, s, material, group) {
  const { x, y, w, h } = r;

  const tl = { x, y };
  const tr = { x: x + w, y };
  const bl = { x, y: y + h };
  const br = { x: x + w, y: y + h };

  const doorX = x + Math.floor((w - s) / (2 * s)) * s;

  const d1 = { x: doorX, y: y + h };
  const d2 = { x: doorX + s, y: y + h };

  return [
    [tl, tr, "wall"],
    [tr, br, "wall"],
    [tl, bl, "wall"],
    [bl, d1, "wall"],
    [d1, d2, "door"],
    [d2, br, "wall"]
  ]
    .filter(([a, b]) => !same(a, b))
    .map(([a, b, k]) =>
      wallData(a, b, k, material, group)
    );
}

class Builder {
  constructor() {
    this.mode = "room";
    this.material = "wood";
    this.history = [];
    this.busy = false;
    this.frame = null;
    this.anchor = null;
    this.press = null;
    this.end = null;
  }

  mount(atlas) {
    this.atlas = atlas;

    this.layer = new PIXI.Container();
    this.layer.name = "WorldAtlasConstruction";
    this.layer.eventMode = "none";
    this.layer.interactiveChildren = false;

    this.art = new PIXI.Graphics();
    this.preview = new PIXI.Graphics();

    this.layer.addChild(this.art, this.preview);

    // Above terrain, below planetary shadows and lighting.
    const root = atlas.rootContainer;

    root.addChildAt(
      this.layer,
      root.getChildIndex(atlas.shadowContainer)
    );

    this.schedule();
  }

  context() {
    if (
      !canvas.ready ||
      canvas.scene?.name !== "World" ||
      !this.layer ||
      this.layer.destroyed ||
      !this.atlas?.rootContainer?.parent
    ) return null;

    const b = this.atlas.getExactScreenBounds();
    const d = canvas.scene.dimensions;
    const m = this.atlas.elevMeta;
    const s = canvas.grid.size;

    if (
      !(s > 0) ||
      !Number.isFinite(b.scale) ||
      b.scale <= 0
    ) return null;

    const map = {
      l: (m?.x_off ?? 0) * d.width,
      t: (m?.y_off ?? 0) * d.height,
      r: ((m?.x_off ?? 0) + (m?.norm_w ?? 1)) * d.width,
      b: ((m?.y_off ?? 0) + (m?.norm_h ?? 1)) * d.height
    };

    const tactical = s * b.scale >= TACTICAL_PX;

    const seam =
      b.left < map.l - 0.01 ||
      b.right > map.r + 0.01;

    return {
      b,
      s,
      map,
      tactical,
      seam,
      scene: canvas.scene,
      ox: Math.floor(b.left / s) * s,
      oy: Math.floor(b.top / s) * s
    };
  }

  schedule() {
    if (this.frame !== null) return;

    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      this.draw();
    });
  }

  draw() {
    const c = this.context();

    if (!this.layer || this.layer.destroyed) return;

    this.layer.visible = !!c && c.tactical && !c.seam;

    if (!this.layer.visible) {
      this.art.clear();
      this.preview.clear();

      if (this.anchor || this.press) this.cancel();

      this.message();
      return;
    }

    this.layer.position.set(c.ox, c.oy);
    this.art.clear();

    const { b, s, ox, oy } = c;

    const inView = (l, t, r, bot) =>
      r >= b.left - 2 * s &&
      l <= b.right + 2 * s &&
      bot >= b.top - 2 * s &&
      t <= b.bottom + 2 * s;

    // Draw visible floors.

    for (const doc of docs(c.scene, "Drawing")) {
      if (!this.onLevel(doc,c.scene)) continue;
      const f = flag(doc);

      if (f?.kind !== "floor" || doc.hidden) continue;

      const w = doc.shape.width;
      const h = doc.shape.height;

      if (!(w > 0 && h > 0)) continue;

      const radius = Math.hypot(w, h) / 2;
      const x = doc.x + w / 2;
      const y = doc.y + h / 2;

      if (!inView(
        x - radius,
        y - radius,
        x + radius,
        y + radius
      )) continue;

      const pal = colours[f.material] ?? colours.wood;

      const ang = (doc.rotation || 0) * Math.PI / 180;
      const cs = Math.cos(ang);
      const sn = Math.sin(ang);

      const pt = (u, v) => [
        x - ox + (u - w / 2) * cs - (v - h / 2) * sn,
        y - oy + (u - w / 2) * sn + (v - h / 2) * cs
      ];

      const line = (a, z) =>
        this.art.moveTo(...a).lineTo(...z);

      this.art.lineStyle(0).beginFill(pal.floor);

      this.art.drawPolygon([
        pt(0, 0),
        pt(w, 0),
        pt(w, h),
        pt(0, h)
      ].flat()).endFill();

      this.art.lineStyle(
        s * 0.018,
        pal.joint,
        0.6
      );

      const step = Math.max(
        s * (f.material === "stone" ? 0.5 : 0.23),
        h / 180
      );

      for (let yy = step; yy < h; yy += step) {
        line(pt(0, yy), pt(w, yy));
      }

      const jointStep = Math.max(
        s * (f.material === "stone" ? 0.75 : 2),
        w / 48
      );

      for (
        let row = 0;
        row < Math.ceil(h / step);
        row++
      ) {
        for (
          let xx = jointStep * (row % 2 ? 0.5 : 1);
          xx < w;
          xx += jointStep
        ) {
          line(
            pt(xx, row * step),
            pt(xx, Math.min(h, (row + 1) * step))
          );
        }
      }
    }

    // Draw visible walls, doors and windows.

    for (const doc of docs(c.scene, "Wall")) {
      if (!this.onLevel(doc,c.scene)) continue;
      const f = flag(doc);

      if (!f || !Array.isArray(doc.c)) continue;

      const [x, y, xx, yy] = doc.c;

      if (!inView(
        Math.min(x, xx),
        Math.min(y, yy),
        Math.max(x, xx),
        Math.max(y, yy)
      )) continue;

      const pal = colours[f.material] ?? colours.wood;

      const door =
        doc.door !== CONST.WALL_DOOR_TYPES.NONE;

      const window = !door && f.kind === "window";

      const open =
        door && doc.ds === CONST.WALL_DOOR_STATES.OPEN;

      const endX = open ? x - (yy - y) : xx;
      const endY = open ? y + (xx - x) : yy;

      const thickness =
        s * (door ? 0.09 : window ? 0.07 : 0.16);

      const stroke = (width, color) =>
        this.art
          .lineStyle(width, color, 1)
          .moveTo(x - ox, y - oy)
          .lineTo(endX - ox, endY - oy);

      stroke(thickness * 1.5, 0x3a3028);

      stroke(
        thickness,
        door ? 0xc39758 :
        window ? 0x91b6bc :
        pal.wall
      );
    }

    this.drawPreview(c);
    this.message();
  }


  currentLevel(scene = canvas.scene) {
    const levels = scene?.levels;
    const active = levels?.get?.(game.user.viewedLevel);
    const all = Array.from(levels?.values?.() ?? []);

    return active ?? (all.length === 1 ? all[0] : null);
  }

  onLevel(doc, scene = canvas.scene) {
    const level = this.currentLevel(scene);
    const ids = Array.from(doc.levels ?? []);

    return !level || !ids.length || ids.includes(level.id);
  }

  levelLabel(scene) {
    return this.currentLevel(scene)?.name ?? "Shared / default level";
  }

  floorCorners(doc) {
    const w = doc.shape.width;
    const h = doc.shape.height;

    const cx = doc.x+w/2;
    const cy = doc.y+h/2;
    const a = (doc.rotation || 0)*Math.PI/180;

    return [
      [-w/2,-h/2],
      [w/2,-h/2],
      [w/2,h/2],
      [-w/2,h/2]
    ].map(([x,y]) => [
      cx+x*Math.cos(a)-y*Math.sin(a),
      cy+x*Math.sin(a)+y*Math.cos(a)
    ]);
  }

  drawPreview(c = this.context()) {
    if (!this.preview || this.preview.destroyed) return;

    const g = this.preview;
    g.clear();

    if (!c || !this.layer.visible) return;

    const {ox,oy,s} = c;

    if (this.selection?.sceneId === c.scene.id) {
      g.lineStyle(s*0.075,0xff675f,1);

      for (const item of this.selection.items) {
        const d = docs(c.scene,item.type).find(
          d=>d.id===item.id
        );

        if (!d || !this.onLevel(d,c.scene)) continue;

        if (item.type === "Wall") {
          g.moveTo(d.c[0]-ox,d.c[1]-oy)
           .lineTo(d.c[2]-ox,d.c[3]-oy);
        } else {
          g.beginFill(0xff675f,0.18);

          g.drawPolygon(
            this.floorCorners(d).flatMap(
              ([x,y])=>[x-ox,y-oy]
            )
          ).endFill();
        }
      }
    }

    if (!this.anchor || !this.end) return;

    const a = this.anchor;
    const b = this.end;

    g.lineStyle(
      s*0.045,
      this.mode==="cut"?0xff675f:0xf8d68d,
      1
    );

    if (["room","floor"].includes(this.mode)) {
      const r = rect(a,b);

      g.beginFill(0xf8d68d,0.18)
       .drawRect(r.x-ox,r.y-oy,r.w,r.h)
       .endFill();
    } else {
      g.moveTo(a.x-ox,a.y-oy)
       .lineTo(b.x-ox,b.y-oy);
    }

    g.beginFill(0xf8d68d)
     .drawCircle(a.x-ox,a.y-oy,s*0.07)
     .endFill();
  }

  point(e,c,snap=true) {
    const r = this.view.getBoundingClientRect();
    const v = canvas.app.renderer.screen;

    if (!r.width || !r.height) return null;

    const p = this.atlas.rootContainer.toLocal(
      new PIXI.Point(
        v.x+(e.clientX-r.left)*v.width/r.width,
        v.y+(e.clientY-r.top)*v.height/r.height
      )
    );

    const q = snap
      ? canvas.grid.getSnappedPoint(p,{
          mode:CONST.GRID_SNAPPING_MODES.VERTEX
        })
      : p;

    if (!q || ![q.x,q.y].every(Number.isFinite)) {
      return null;
    }

    const xy = {
      x:snap?Math.round(q.x):q.x,
      y:snap?Math.round(q.y):q.y
    };

    return (
      xy.x<c.map.l ||
      xy.x>c.map.r ||
      xy.y<c.map.t ||
      xy.y>c.map.b
    ) ? null : xy;
  }

  message(text) {
    if (!this.status) return;

    const c = this.context();
    const level = this.levelLabel(c?.scene);

    this.status.textContent = level+" | "+(text ?? (
      this.busy ? "Saving..." :
      this.mode==="navigate" ? "Pan and pinch normally." :
      !c?.tactical ? "Zoom in until the tactical grid appears." :
      c.seam ? "Pan away from the wrap boundary." :
      this.selection
        ? this.selection.items.length+" objects selected. "+
          (this.selection.shared
            ?"Shared objects affect other levels. ":"")+
          "Tap Delete selected." :
      ["erase","eraseRoom"].includes(this.mode)
        ? "Tap a wall or floor to select." :
      this.mode==="cut"
        ? "Draw along one wall to remove a section." :
      this.anchor
        ? "Tap the end point or drag to finish." :
      "Drag or tap two grid corners."
    ));

    const del = this.panel?.querySelector(
      "[data-action=delete]"
    );

    if (del) del.disabled = !this.selection || this.busy;
  }

  cancel() {
    this.anchor = this.end = this.press = this.selection = null;

    if (this.preview && !this.preview.destroyed) {
      this.preview.clear();
    }

    this.message();
  }

  setMode(mode) {
    this.cancel();
    this.mode = mode;

    if (this.surface) {
      this.surface.style.pointerEvents =
        mode==="navigate"?"none":"auto";
    }

    for (const button of
      this.panel?.querySelectorAll("[data-mode]") ?? []
    ) {
      button.style.background =
        button.dataset.mode===mode?"#806039":"#302c26";

      button.setAttribute(
        "aria-pressed",
        String(button.dataset.mode===mode)
      );
    }

    this.message();
  }

  enable() {
    if (
      this.panel ||
      !game.user.isGM ||
      canvas.scene?.name!=="World"
    ) return;

    if (canvas.scene.grid.type!==CONST.GRID_TYPES.SQUARE) {
      ui.notifications.warn("Atlas Builder needs a square grid.");
      return;
    }

    this.view = canvas.app.view ?? canvas.app.renderer.view;

    if (!this.view?.parentElement) return;

    this.events = new AbortController();

    // Separate transparent Pencil input surface.

    this.surface = document.createElement("div");
    this.surface.id = "atlas-builder-input";

    Object.assign(this.surface.style,{
      position:"fixed",
      background:"transparent",
      zIndex:getComputedStyle(this.view).zIndex,
      touchAction:"none",
      userSelect:"none",
      webkitUserSelect:"none",
      pointerEvents:"auto"
    });

    this.view.insertAdjacentElement("afterend",this.surface);

    const sizeSurface = ()=>{
      const r=this.view.getBoundingClientRect();

      Object.assign(this.surface.style,{
        left:r.left+"px",
        top:r.top+"px",
        width:r.width+"px",
        height:r.height+"px"
      });
    };

    sizeSurface();

    const listen = (target,type,fn)=>
      target.addEventListener(type,fn,{
        capture:true,
        passive:false,
        signal:this.events.signal
      });

    const hit = e =>
      this.mode!=="navigate" &&
      e.composedPath().includes(this.surface);

    const stop = e => {
      if(e.cancelable) e.preventDefault();
      e.stopImmediatePropagation();
    };

    listen(window,"resize",sizeSurface);

    // Prevent native touch-navigation handlers from
    // receiving construction gestures.

    for (const type of [
      "touchstart","touchmove","touchend",
      "touchcancel","contextmenu"
    ]) {
      listen(window,type,e=>{
        if(hit(e)) stop(e);
      });
    }

    listen(window,"pointerdown",e=>{
      if(!hit(e)) return;

      stop(e);

      if(e.button!==0 || !e.isPrimary || this.busy) return;

      const c=this.context();

      if(!c?.tactical || c.seam) {
        this.message();
        return;
      }

      if(["erase","eraseRoom"].includes(this.mode)) {
        const p=this.point(e,c,false);
        if(p) this.selectAt(p,c);
        return;
      }

      const p=this.point(e,c);

      if(!p) return;

      this.press={
        id:e.pointerId,
        existed:!!this.anchor,
        level:this.currentLevel(c.scene)?.id
      };

      this.anchor??=p;
      this.end=p;

      try{
        this.surface.setPointerCapture(e.pointerId);
      }catch{}

      this.drawPreview(c);
    });

    listen(window,"pointermove",e=>{
      if(!hit(e)) return;

      stop(e);

      if(!this.anchor || !e.isPrimary) return;

      const c=this.context();

      if(!c?.tactical || c.seam) {
        this.cancel();
        return;
      }

      const p=this.point(e,c);

      if(p){
        this.end=p;
        this.drawPreview(c);
      }
    });

    listen(window,"pointerup",e=>{
      if(!hit(e)) return;

      stop(e);

      if(!this.press || this.press.id!==e.pointerId) return;

      const press=this.press;
      this.press=null;

      const c=this.context();

      const p=c?.tactical&&!c.seam
        ? this.point(e,c)
        : null;

      if(
        !p ||
        !this.anchor ||
        press.level!==this.currentLevel(c.scene)?.id
      ) {
        this.cancel();
        return;
      }

      if(!same(this.anchor,p)){
        const a=this.anchor;

        this.cancel();
        void this.commit(a,p,c);

      }else if(press.existed){

        this.cancel();

      }else{

        this.end=p;
        this.drawPreview(c);
        this.message();
      }
    });

    listen(window,"pointercancel",e=>{
      if(hit(e)){
        stop(e);
        this.cancel();
      }
    });

    listen(window,"keydown",e=>{
      if(
        e.key!=="Escape" ||
        (!this.anchor&&!this.selection)
      ) return;

      if(
        e.target?.isContentEditable ||
        /^(INPUT|SELECT|TEXTAREA)$/.test(e.target?.tagName)
      ) return;

      stop(e);
      this.cancel();
    });

    this.panel=document.createElement("div");

    Object.assign(this.panel.style,{
      position:"fixed",
      top:"80px",
      left:"50%",
      transform:"translateX(-50%)",
      zIndex:"1001",
      width:"min(640px, calc(100vw - 145px))",
      padding:"9px",
      color:"#eddbb9",
      background:"#201d20f5",
      border:"1px solid #927447",
      borderRadius:"8px",
      boxShadow:"0 3px 15px #0008",
      fontSize:"13px"
    });

    this.panel.innerHTML=`
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong>Atlas Builder</strong>

        <label>Material
          <select data-material style="width:auto;color:inherit">
            <option value="wood">Timber</option>
            <option value="stone">Stone</option>
          </select>
        </label>
      </div>

      <div style="display:flex;flex-wrap:wrap;gap:5px;margin:7px 0">
        <button type="button" data-mode="room">Room</button>
        <button type="button" data-mode="wall">Wall</button>
        <button type="button" data-mode="door">Door</button>
        <button type="button" data-mode="window">Window</button>
        <button type="button" data-mode="floor">Floor</button>
        <button type="button" data-mode="cut">Cut wall</button>
        <button type="button" data-mode="erase">Erase piece</button>
        <button type="button" data-mode="eraseRoom">Erase room</button>
        <button type="button" data-action="delete">Delete selected</button>
        <button type="button" data-mode="navigate">Navigate</button>
        <button type="button" data-action="cancel">Cancel</button>
        <button type="button" data-action="undo">Undo</button>
        <button type="button" data-action="done">Done</button>
      </div>

      <div data-status role="status"></div>
    `;

    document.body.appendChild(this.panel);

    this.status=this.panel.querySelector("[data-status]");

    for(const b of this.panel.querySelectorAll("button")){
      Object.assign(b.style,{
        width:"auto",
        minHeight:"44px",
        flex:"1 0 auto",
        color:"inherit"
      });

      const action=b.dataset.action;

      if(b.dataset.mode){
        b.addEventListener("click",()=>
          this.setMode(b.dataset.mode)
        );
      }

      if(action==="delete"){
        b.addEventListener("click",()=>
          void this.deleteSelected()
        );
      }

      if(action==="cancel"){
        b.addEventListener("click",()=>this.cancel());
      }

      if(action==="undo"){
        b.addEventListener("click",()=>void this.undo());
      }

      if(action==="done"){
        b.addEventListener("click",()=>{
          this.disable();

          void ui.controls.activate({
            control:"tokens",
            tool:"select"
          });
        });
      }
    }

    const material=this.panel.querySelector("[data-material]");

    material.value=this.material;

    material.addEventListener("change",()=>{
      this.material=material.value;
    });

    this.setMode("room");
  }

  disable() {
    this.events?.abort();
    this.surface?.remove();
    this.panel?.remove();

    this.surface=this.panel=this.status=this.view=this.events=null;

    this.cancel();
  }

  selectAt(p,c) {
    this.selection=null;

    const allWalls=docs(c.scene,"Wall").filter(
      d=>flag(d)&&this.onLevel(d,c.scene)
    );

    const floors=docs(c.scene,"Drawing").filter(
      d=>flag(d)?.kind==="floor" &&
         !d.hidden &&
         this.onLevel(d,c.scene)
    );

    const distance=doc=>{
      const [x,y,xx,yy]=doc.c;
      const dx=xx-x;
      const dy=yy-y;

      const t=Math.max(0,Math.min(1,
        ((p.x-x)*dx+(p.y-y)*dy)/(dx*dx+dy*dy||1)
      ));

      return Math.hypot(
        p.x-x-t*dx,
        p.y-y-t*dy
      );
    };

    const wall=allWalls
      .map(d=>({d,dist:distance(d)}))
      .filter(o=>o.dist<=Math.min(c.s*0.45,14/c.b.scale))
      .sort((a,b)=>a.dist-b.dist)[0]?.d;

    const floor=floors.slice().reverse().find(d=>{
      const w=d.shape.width;
      const h=d.shape.height;
      const cx=d.x+w/2;
      const cy=d.y+h/2;

      const a=-(d.rotation||0)*Math.PI/180;
      const x=p.x-cx;
      const y=p.y-cy;

      return (
        Math.abs(x*Math.cos(a)-y*Math.sin(a))<=w/2 &&
        Math.abs(x*Math.sin(a)+y*Math.cos(a))<=h/2
      );
    });

    const doc=this.mode==="eraseRoom"
      ? (floor??wall)
      : (wall??floor);

    if(!doc){
      this.drawPreview(c);
      this.message("No builder object here.");
      return;
    }

    const group=flag(doc).group;

    const items=this.mode==="eraseRoom"&&group
      ? ["Wall","Drawing"].flatMap(type=>
          docs(c.scene,type)
            .filter(d=>
              flag(d)?.group===group &&
              this.onLevel(d,c.scene)
            )
            .map(d=>({type,id:d.id}))
        )
      : [{type:doc===wall?"Wall":"Drawing",id:doc.id}];

    const shared=(c.scene.levels?.size??0)>1 &&
      items.some(({type,id})=>{
        const d=docs(c.scene,type).find(d=>d.id===id);
        return Array.from(d?.levels??[]).length!==1;
      });

    this.selection={
      sceneId:c.scene.id,
      level:this.currentLevel(c.scene)?.id,
      items,
      shared
    };

    this.drawPreview(c);
    this.message();
  }

  async deleteSelected() {
    const c=this.context();
    const selected=this.selection;

    if(
      !c?.tactical ||
      c.seam ||
      !selected ||
      c.scene.id!==selected.sceneId ||
      selected.level!==this.currentLevel(c.scene)?.id
    ) return;

    if(
      (c.scene.levels?.size??0)>0 &&
      !this.currentLevel(c.scene)
    ) return;

    const before=selected.items.flatMap(({type,id})=>{
      const d=docs(c.scene,type).find(d=>
        d.id===id &&
        flag(d) &&
        this.onLevel(d,c.scene)
      );

      return d?[{type,data:d.toObject()}]:[];
    });

    if(!before.length)return;

    this.cancel();

    await this.applyEdit(c.scene,before,[]);
  }

  async applyEdit(scene,before,after) {
    if(
      this.busy ||
      !game.user.isGM ||
      canvas.scene!==scene
    ) return;

    const levelId=this.currentLevel(scene)?.id;

    this.busy=true;
    this.message();

    try{
      await this.restore(scene,after);
      await this.remove(scene,before);

      this.history.push({
        sceneId:scene.id,
        levelId,
        before,
        after
      });

      ui.notifications.info("Construction updated.");

    }catch(error){

      console.error("Atlas Builder edit",error);

      try{
        await this.restore(scene,before);
        await this.remove(scene,after);

      }catch(recovery){

        console.error("Atlas Builder recovery",recovery);

        this.history.push({
          sceneId:scene.id,
          levelId,
          before,
          after
        });

        ui.notifications.error(
          "Partial edit. Use Undo to retry recovery."
        );
      }

      ui.notifications.error("Construction edit failed.");

    }finally{

      this.busy=false;
      this.schedule();
      this.message();
    }
  }

  async restore(scene,entries) {
    for(const type of ["Wall","Drawing"]){

      const missing=entries.filter(e=>
        e.type===type &&
        !docs(scene,type).some(d=>d.id===e.data._id)
      );

      if(!missing.length)continue;

      const made=await scene.createEmbeddedDocuments(
        type,
        missing.map(e=>foundry.utils.deepClone(e.data)),
        {keepId:true}
      );

      if(
        made.length!==missing.length ||
        missing.some(e=>!made.some(d=>d.id===e.data._id))
      ) {
        throw Error("Not all construction documents were restored.");
      }
    }
  }

  async remove(scene,entries) {
    for(const type of ["Wall","Drawing"]){

      const ids=entries
        .filter(e=>
          e.type===type &&
          docs(scene,type).some(d=>d.id===e.data._id)
        )
        .map(e=>e.data._id);

      if(ids.length){
        await scene.deleteEmbeddedDocuments(type,ids);
      }

      if(ids.some(id=>docs(scene,type).some(d=>d.id===id))){
        throw Error("Not all documents were removed.");
      }
    }
  }

  async commit(a,b,c) {
    if(
      this.busy ||
      !game.user.isGM ||
      canvas.scene!==c.scene ||
      same(a,b)
    ) return;

    const s=c.s;
    const r=rect(a,b);
    const scene=c.scene;
    const mode=this.mode;
    const level=this.currentLevel(scene);

    if((scene.levels?.size??0)>0&&!level){
      ui.notifications.warn("Select a native Scene Level first.");
      return;
    }

    if(r.w>MAX_CELLS*s||r.h>MAX_CELLS*s){
      ui.notifications.warn("Build in sections up to 64 squares.");
      return;
    }

    if(!["room","floor","wall","door","window","cut"].includes(mode)){
      return;
    }

    if(
      ["door","window"].includes(mode) &&
      Math.hypot(r.w,r.h)>4*s
    ){
      ui.notifications.warn("Doors and windows must be 4 squares or shorter.");
      return;
    }

    const existing=docs(scene,"Wall").filter(
      d=>this.onLevel(d,scene)
    );

    const hits=existing.filter(
      d=>overlaps([a.x,a.y,b.x,b.y],d.c)
    );

    const entry=(type,data)=>({
      type,
      data:{...data,_id:foundry.utils.randomID()}
    });

    // Replace a section of an existing solid wall.

    if(["door","window","cut"].includes(mode)&&hits.length){

      const old=hits[0];
      const f=flag(old);

      if(
        hits.length!==1 ||
        !f ||
        old.door!==CONST.WALL_DOOR_TYPES.NONE ||
        f.kind==="window"
      ){
        ui.notifications.warn("Draw within one solid Atlas Builder wall.");
        return;
      }

      if(
        (scene.levels?.size??0)>1 &&
        Array.from(old.levels??[]).length!==1
      ){
        ui.notifications.warn(
          "Assign this shared wall to one native level before cutting it."
        );
        return;
      }

      const [x,y,xx,yy]=old.c;
      const dx=xx-x;
      const dy=yy-y;
      const L=Math.hypot(dx,dy);

      const t=p=>((p.x-x)*dx+(p.y-y)*dy)/(L*L);

      let p1=a;
      let p2=b;

      if(t(p1)>t(p2)){
        [p1,p2]=[p2,p1];
      }

      if(t(p1)<-1e-6||t(p2)>1+1e-6){
        ui.notifications.warn(
          "Both endpoints must lie on the selected wall."
        );
        return;
      }

      const source=old.toObject();
      const after=[];

      const section=(u,v,kind)=>{
        if(same(u,v))return;

        const data=foundry.utils.deepClone(source);

        delete data._id;
        delete data._stats;

        data.c=[u.x,u.y,v.x,v.y];

        if(kind!=="wall"){
          const opened=wallData(
            u,v,kind,f.material,f.group
          );

          Object.assign(data,{
            move:opened.move,
            sight:opened.sight,
            light:opened.light,
            sound:opened.sound,
            door:opened.door,
            ds:opened.ds,
            dir:opened.dir
          });
        }

        data.flags[ID].builder={...f,kind};

        after.push(entry("Wall",data));
      };

      section({x,y},p1,"wall");

      if(mode!=="cut"){
        section(p1,p2,mode);
      }

      section(p2,{x:xx,y:yy},"wall");

      await this.applyEdit(
        scene,
        [{type:"Wall",data:source}],
        after
      );

      return;
    }

    if(mode==="cut"){
      ui.notifications.warn(
        "Draw along an existing solid atlas wall."
      );
      return;
    }

    const floor=mode==="room"||mode==="floor";

    if(
      floor &&
      (r.w<s||r.h<s||(mode==="room"&&r.w<3*s))
    ){
      ui.notifications.warn("Room needs at least 3 x 1 squares.");
      return;
    }

    const group=foundry.utils.randomID();
    const material=this.material;

    const walls=mode==="room"
      ? roomWalls(r,s,material,group)
      : floor
        ? []
        : [wallData(a,b,mode,material,group)];

    if(walls.some(w=>existing.some(d=>overlaps(w.c,d.c)))){
      ui.notifications.warn("A wall already overlaps this line.");
      return;
    }

    // Assign the new construction to the viewed level.

    const levelData=level?{levels:[level.id]}:{};

    const after=walls.map(w=>
      entry("Wall",{...w,...levelData})
    );

    if(floor){

      const bottom=level?.elevation?.bottom;
      const top=level?.elevation?.top;

      const elevation=Number.isFinite(bottom)
        ? bottom
        : Number.isFinite(top)
          ? Math.min(0,top-5)
          : 0;

      after.push(entry("Drawing",{
        author:game.user.id,
        name:"Atlas floor",
        x:r.x,
        y:r.y,
        elevation,
        rotation:0,

        ...levelData,

        shape:{
          type:"r",
          width:r.w,
          height:r.h
        },

        fillType:0,
        fillAlpha:0,
        strokeAlpha:0,
        strokeWidth:1,
        hidden:false,

        flags:{
          [ID]:{
            builder:{
              kind:"floor",
              material,
              group
            }
          }
        }
      }));
    }

    await this.applyEdit(scene,[],after);
  }

  async undo() {
    if(
      this.busy ||
      !game.user.isGM ||
      canvas.scene?.name!=="World"
    ) return;

    const scene=canvas.scene;
    const levelId=this.currentLevel(scene)?.id;

    const index=this.history.findLastIndex(
      h=>h.sceneId===scene.id&&h.levelId===levelId
    );

    if(index===-1){
      ui.notifications.info("Nothing to undo this session.");
      return;
    }

    const op=this.history[index];

    this.cancel();
    this.busy=true;
    this.message();

    try{
      await this.restore(scene,op.before);
      await this.remove(scene,op.after);

      this.history.splice(index,1);

      ui.notifications.info("Construction undone.");

    }catch(error){

      console.error(error);
      ui.notifications.error("Undo failed. Retry Undo.");

    }finally{

      this.busy=false;
      this.schedule();
      this.message();
    }
  }

  tearDown() {
    this.disable();

    if (this.frame !== null) {
      cancelAnimationFrame(this.frame);
    }

    this.frame = null;

    if (this.layer && !this.layer.destroyed) {
      this.layer.destroy({ children: true });
    }

    this.layer = this.art = this.preview = null;
  }
}

export const atlasBuilder = new Builder();

// Add the builder button to the native toolbar.

Hooks.on("getSceneControlButtons", controls => {
  if (!controls.tokens?.tools) return;

  const tools = controls.tokens.tools;

  tools.worldAtlasBuilder = {
    name: "worldAtlasBuilder",
    title: "World Atlas - Builder",
    icon: "fa-solid fa-hammer",

    order: Math.max(
      0,
      ...Object.values(tools).map(
        t => Number(t.order) || 0
      )
    ) + 1,

    visible:
      !!game.user?.isGM &&
      (!canvas.scene || canvas.scene.name === "World"),

    control: false,
    interaction: false,
    creation: false,

    onChange: (_event, active) =>
      active
        ? atlasBuilder.enable()
        : atlasBuilder.disable()
  };
});

// Mount after the main World Atlas has loaded.

Hooks.on("worldAtlasMounted", atlas => {
  try {
    atlasBuilder.mount(atlas);
  } catch (error) {

    console.error(
      "World Atlas Builder: could not mount",
      error
    );

    ui.notifications.error(
      "Atlas Builder could not mount; the world renderer is unchanged."
    );
  }
});

Hooks.on("canvasPan", () =>
  atlasBuilder.schedule()
);

Hooks.on("canvasTearDown", () =>
  atlasBuilder.tearDown()
);

for (const event of [
  "createWall",
  "updateWall",
  "deleteWall",
  "createDrawing",
  "updateDrawing",
  "deleteDrawing"
]) {
  Hooks.on(event, doc => {
    if (doc.parent?.id === canvas.scene?.id) {
      atlasBuilder.schedule();
    }
  });
}

// Refresh construction when the native Scene Level changes.

let atlasBuilderLevelTimer = null;

Hooks.on("worldAtlasMounted", () => {
  clearInterval(atlasBuilderLevelTimer);

  if (canvas.scene?.name !== "World") return;

  let last = game.user.viewedLevel;

  atlasBuilderLevelTimer = setInterval(() => {
    const current = game.user.viewedLevel;

    if (current === last) return;

    last = current;
    atlasBuilder.cancel();
    atlasBuilder.schedule();

  }, 250);
});

Hooks.on("canvasTearDown", () => {
  clearInterval(atlasBuilderLevelTimer);
  atlasBuilderLevelTimer = null;
});
