import { atlasBuilder } from "./atlas-builder.js";

const ID = "world-atlas";
const MAX_GRADE = 8;

const rad = a => a*Math.PI/180;
const angle = a => ((a%360)+360)%360;

function hash(text) {
    let n = 2166136261;

    for (const c of text)
        n = Math.imul(n^c.charCodeAt(0),16777619);

    return n>>>0;
}

function rotate(x,y,a) {
    const c = Math.cos(rad(a));
    const s = Math.sin(rad(a));

    return {x:x*c-y*s,y:x*s+y*c};
}

function bounds(points,padding=0) {
    return {
        l:Math.min(...points.map(p=>p.x))-padding,
        t:Math.min(...points.map(p=>p.y))-padding,
        r:Math.max(...points.map(p=>p.x))+padding,
        b:Math.max(...points.map(p=>p.y))+padding
    };
}

function boxOf(r,pad=0) {
    return bounds([
        [-pad,-pad],
        [r.w+pad,-pad],
        [r.w+pad,r.h+pad],
        [-pad,r.h+pad]
    ].map(([u,v])=>r.project(u,v)));
}

function overlaps(a,b) {
    return (
        a.l<=b.r &&
        a.r>=b.l &&
        a.t<=b.b &&
        a.b>=b.t
    );
}

function rect(cx,cy,w,h,a) {
    w = Math.round(w);
    h = Math.round(h);
    a = angle(a);

    const x = Math.round(cx-w/2);
    const y = Math.round(cy-h/2);

    return {
        x,y,w,h,a,

        project(u,v) {
            const p = rotate(
                u-w/2,
                v-h/2,
                a
            );

            return {
                x:x+w/2+p.x,
                y:y+h/2+p.y
            };
        }
    };
}

// =========================================
// ARCHITECTURAL FLOOR PLANS
// =========================================

function plan(kind,seed) {

    const cols =
        kind==="Tavern" ? 12 :
        kind==="Workshop" ? 10 :
        kind==="Cottage" ? 7 : 9;

    const rows =
        kind==="Tavern" ? 8 :
        kind==="Workshop" ? 7 :
        6+seed%2;

    const splitX = Math.floor(cols/2);

    const splitY = kind==="Tavern"
        ? 3 : Math.floor(rows/2);

    const doorX = Math.floor(cols/2);

    const edges = [];

    function edge(x,y,X,Y,openings=[]) {
        const len = Math.hypot(X-x,Y-y);

        const point = t => [
            x+(X-x)*t/len,
            y+(Y-y)*t/len
        ];

        let last = 0;

        for (const [a,b,k] of openings) {

            if (a>last)
                edges.push([
                    ...point(last),
                    ...point(a),
                    "wall"
                ]);

            edges.push([
                ...point(a),
                ...point(b),
                k
            ]);

            last = b;
        }

        if (last<len)
            edges.push([
                ...point(last),
                ...point(len),
                "wall"
            ]);
    }

    // Exterior walls.

    edge(0,0,cols,0,[
        [1,2,"window"],
        [splitX+1,splitX+2,"window"]
    ]);

    edge(0,rows,cols,rows,[
        [doorX,doorX+1,"door"]
    ]);

    edge(0,0,0,rows,[
        [splitY+1,splitY+2,"window"]
    ]);

    edge(cols,0,cols,rows,[
        [splitY+1,splitY+2,"window"]
    ]);

    // Different room layouts for different uses.

    if (kind==="Cottage" || kind==="Workshop") {

        edge(0,splitY,cols,splitY,[
            [doorX,doorX+1,"door"]
        ]);

    } else {

        edge(0,splitY,cols,splitY,[
            [1,2,"door"],
            [splitX+1,splitX+2,"door"]
        ]);

        edge(splitX,0,splitX,splitY);
    }

    return {
        kind,cols,rows,doorX,edges
    };
}

// =========================================
// SETTLEMENT LAYOUT
// =========================================

function layout(cx,cy,s,seed) {

    const heading = seed%2 ? 20 : -20;

    const street = (u,v)=>{
        const p = rotate(u*s,v*s,heading);

        return {
            x:cx+p.x,
            y:cy+p.y
        };
    };

    const kinds = [
        "Cottage",
        "Tavern",
        "House",
        "House",
        "Workshop",
        "Cottage"
    ];

    const buildings = [];

    const roads = [
        rect(cx,cy,60*s,3*s,heading)
    ];

    for (let i=0;i<kinds.length;i++) {

        const side = i<3 ? -1 : 1;

        const center = street(
            (i%3-1)*20,
            side*12
        );

        const p = plan(
            kinds[i],
            hash(seed+":"+i)
        );

        // Natural variation in building alignment.

        const tilt =
            (hash("tilt:"+seed+":"+i)%9)-4;

        const r = rect(
            center.x,
            center.y,
            p.cols*s,
            p.rows*s,
            heading+(side===1?180:0)+tilt
        );

        buildings.push({p,r});

        // Connect the front door to the main road.

        const door = r.project(
            (p.doorX+.5)*s,
            p.rows*s
        );

        const d = rotate(
            door.x-cx,
            door.y-cy,
            -heading
        );

        const end = street(d.x/s,side*1.5);

        const dx = end.x-door.x;
        const dy = end.y-door.y;

        roads.push(rect(
            (door.x+end.x)/2,
            (door.y+end.y)/2,
            Math.hypot(dx,dy),
            1.2*s,
            Math.atan2(dy,dx)*180/Math.PI
        ));
    }

    return {buildings,roads};
}

// =========================================
// GENERATION AND VALIDATION
// =========================================

async function generate() {

    if (
        !game.user?.isGM ||
        canvas.scene?.name!=="World" ||
        atlasBuilder.busy
    ) return;

    const c = atlasBuilder.context();
    const atlas = game.worldAtlas;

    if (!c || c.seam || c.s*c.b.scale<5) {
        ui.notifications.warn(
            "Zoom to a small land area, away from the seam."
        );
        return;
    }

    const scene = c.scene;
    const s = c.s;
    const level = atlasBuilder.currentLevel(scene);

    if (
        scene.grid.type!==CONST.GRID_TYPES.SQUARE ||
        scene.grid.distance!==5 ||
        (scene.levels?.size && !level)
    ) {
        ui.notifications.warn(
            "Use a square 5ft grid and select a native level."
        );
        return;
    }

    const center = canvas.grid.getSnappedPoint(
        {
            x:(c.b.left+c.b.right)/2,
            y:(c.b.top+c.b.bottom)/2
        },
        {
            mode:CONST.GRID_SNAPPING_MODES.VERTEX
        }
    );

    const seed = hash(
        scene.id+":"+center.x+":"+center.y
    );

    const {buildings,roads} = layout(
        center.x,center.y,s,seed
    );

    const plots = buildings.map(
        ({r})=>boxOf(r,s)
    );

    if (plots.some((p,i)=>
        plots.some((q,j)=>
            i!==j && overlaps(p,q)
        )
    )) {
        ui.notifications.warn(
            "Generated plots overlap. Move slightly and retry."
        );
        return;
    }

    const all = [
        ...buildings.map(b=>b.r),
        ...roads
    ];

    const boxes = all.map(r=>boxOf(r,3*s));

    const area = {
        l:Math.min(...boxes.map(b=>b.l)),
        t:Math.min(...boxes.map(b=>b.t)),
        r:Math.max(...boxes.map(b=>b.r)),
        b:Math.max(...boxes.map(b=>b.b))
    };

    if (
        area.l<Math.max(c.map.l,c.b.left) ||
        area.r>Math.min(c.map.r,c.b.right) ||
        area.t<Math.max(c.map.t,c.b.top) ||
        area.b>Math.min(c.map.b,c.b.bottom)
    ) {
        ui.notifications.warn(
            "Zoom out until the whole settlement plot fits."
        );
        return;
    }

    // Sample elevation and terrain grade.

    for (const r of all) {

        const count = Math.max(
            2,Math.ceil(r.w/(8*s))
        );

        for (let i=0;i<=count;i++) {

            for (const v of [0,.5,1]) {

                const p = r.project(
                    i/count*r.w,
                    v*r.h
                );

                const z = atlas.getElevationAt(
                    p.x,p.y,true
                );

                const grade = atlas.getTerrainSlopeAt(
                    p.x,p.y
                )?.grade;

                if (
                    !Number.isFinite(z) ||
                    z<=0 ||
                    !Number.isFinite(grade) ||
                    grade>MAX_GRADE
                ) {
                    ui.notifications.warn(
                        "Choose dry, flatter ground (grade under "+
                        MAX_GRADE+"%)."
                    );
                    return;
                }
            }
        }
    }

    const index = game.worldAtlasIndex;

    if (!index)
        return ui.notifications.warn(
            "Explorer index is not ready."
        );

    if (index.query(area).rows.some(r=>

        ["Wall","Drawing","Tile","Token"]
            .includes(r.type) &&

        (
            !level ||
            !r.levels?.length ||
            r.levels.includes(level.id)
        )

    )) {
        ui.notifications.warn(
            "Settlement overlaps existing construction. Choose empty ground."
        );
        return;
    }

    const name = window.prompt(
        "Name this hamlet",
        "Test hamlet"
    )?.trim();

    if (!name) return;

    if (!window.confirm(
        "Create "+name+
        ": six buildings, a main road and six entrance paths?"
    )) return;

    const settlement = foundry.utils.randomID();
    const roadGroup = foundry.utils.randomID();

    const levelData = level
        ? {levels:[level.id]}
        : {};

    const bottom = level?.elevation?.bottom;
    const top = level?.elevation?.top;

    const elevation = Number.isFinite(bottom)
        ? bottom
        : Number.isFinite(top)
            ? Math.min(0,top-5)
            : 0;

    const after = [];

    function drawing(r,label,flags) {

        after.push({
            type:"Drawing",

            data:{
                _id:foundry.utils.randomID(),
                author:game.user.id,
                name:label,

                x:r.x,
                y:r.y,

                rotation:r.a,
                elevation,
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

                flags:{[ID]:flags}
            }
        });
    }

    // Save roads as editable drawing documents.

    for (const r of roads) {

        drawing(r,name+" — Roads",{

            builder:{
                group:roadGroup,
                kind:"road",
                material:"earth",
                name:name+" — Roads"
            },

            settlement:{
                id:settlement,
                name,
                seed,
                version:1
            }
        });
    }

    // Generate native walls, floors and doors.

    buildings.forEach(({p,r},i)=>{

        const group = foundry.utils.randomID();

        const label =
            name+" — "+p.kind+" "+(i+1);

        const material = p.kind==="Workshop"
            ? "stone" : "wood";

        const flag = kind=>({
            group,
            kind,
            material,
            name:label
        });

        for (const [a,b,A,B,kind] of p.edges) {

            const points = [
                r.project(a*s,b*s),
                r.project(A*s,B*s)
            ];

            after.push({
                type:"Wall",

                data:{
                    _id:foundry.utils.randomID(),

                    c:points.flatMap(
                        p=>[p.x,p.y]
                    ).map(Math.round),

                    move:CONST.WALL_MOVEMENT_TYPES.NORMAL,

                    sight:kind==="window"
                        ? CONST.WALL_SENSE_TYPES.NONE
                        : CONST.WALL_SENSE_TYPES.NORMAL,

                    light:kind==="window"
                        ? CONST.WALL_SENSE_TYPES.NONE
                        : CONST.WALL_SENSE_TYPES.NORMAL,

                    sound:CONST.WALL_SENSE_TYPES.NORMAL,

                    door:kind==="door"
                        ? CONST.WALL_DOOR_TYPES.DOOR
                        : CONST.WALL_DOOR_TYPES.NONE,

                    ds:CONST.WALL_DOOR_STATES.CLOSED,
                    dir:CONST.WALL_DIRECTIONS.BOTH,

                    ...levelData,

                    flags:{
                        [ID]:{
                            builder:flag(kind),

                            settlement:{
                                id:settlement,
                                name
                            }
                        }
                    }
                }
            });
        }

        drawing(r,label,{

            builder:flag("floor"),

            localGrid:{
                ...r.project(0,0),
                angle:rad(r.a),
                cell:s,
                cols:p.cols,
                rows:p.rows
            },

            generator:{
                seed:hash(seed+":"+i),
                type:p.kind,
                version:1
            },

            settlement:{
                id:settlement,
                name,
                seed,
                version:1
            }
        });
    });

    // One undoable operation for the entire hamlet.

    await atlasBuilder.applyEdit(
        scene,[],after
    );
}

// =========================================
// FOUNDRY TOOLBAR
// =========================================

Hooks.on("getSceneControlButtons",controls=>{

    const tools = controls.tokens?.tools;

    if (!tools) return;

    tools.atlasGenerateHamlet = {
        name:"atlasGenerateHamlet",

        title:"World Atlas — Generate hamlet",

        icon:"fa-solid fa-city",
        button:true,

        visible:!!game.user?.isGM,

        order:Math.max(
            0,
            ...Object.values(tools)
                .map(t=>Number(t.order)||0)
        )+1,

        onChange:()=>void generate().catch(e=>{
            console.error("Atlas settlement",e);

            ui.notifications.error(
                "Hamlet failed: "+e.message
            );
        })
    };
});
