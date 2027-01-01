"""Pagurath transport pass. Preview only: no terrain edits or Foundry documents.

Run beside 18_plan_civilisation.py and its outputs. Routes are corridors at
planning resolution, not final roads, harbours or navigable 5-ft geometry.
"""
from pathlib import Path
import importlib.util
import json
import math
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from PIL import Image

PLAN = "world_civilisation_plan_v2.json"
OUTPUT = "world_transport_plan_v1.json"
SEA_WIDTH = 768
MAX_LANDING_GAP_MI = .50
MAX_SITE_SNAP_MI = .20
FORESTS = {3, 4, 5, 6}

# The central exclusion is a temporary planning assumption, not a canonical
# Smoke Circle boundary. Edit the generated rules file or replace with surveyed
# hazards. The optional world_smoke_zones.json is additional, not a substitute.
DEFAULT = {
    "version": 1,
    "coordinate_space": "raster_uv",
    "void_exclusion": {"uv": [.50, .51], "radius_uv": [.12, .30],
                       "status": "provisional_extent"},
    "trade": [
        {"from": 8, "to": 9, "kind": "protected_trade", "cargo": ["food", "livestock"]},
        {"from": 9, "to": 7, "kind": "protected_trade", "cargo": ["food", "manufactured_goods"]},
        *[{"from": n, "to": 7, "kind": "trade", "cargo": ["timber", "manufactured_goods"]}
          for n in sorted(FORESTS)],
        {"from": 10, "to": 8, "kind": "trade", "cargo": ["fish", "seaweed", "food"]},
        {"from": 11, "to": 7, "kind": "trade", "cargo": ["fish", "manufactured_goods"]},
        {"from": 11, "to": 8, "kind": "trade", "cargo": ["fish", "food"]},
        {"from": 1, "to": 8, "kind": "trade", "cargo": ["salt", "food"]},
        {"from": 1, "to": 7, "kind": "trade", "cargo": ["salt", "manufactured_goods"]},
        {"from": 1, "to": 11, "kind": "trade", "cargo": ["salt", "fish"]},
        {"from": 3, "to": 2, "kind": "pilgrimage", "cargo": []},
        {"from": 11, "to": 12, "kind": "restricted", "cargo": [],
         "note": "Potential foreign access only; not regular trade"}
    ],
    "notes": "Trade links are suggested, not established treaties or cargo volumes. "
             "Ordinary sailing avoids provisional Void Sea ellipse and authored smoke circles. "
             "No shipping-time or wind simulation yet."
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def resize(a, w, h, mode):
    return np.asarray(Image.fromarray(a).resize((w, h), mode)).copy()


def planar_dist(a, b, width, height):
    dx = abs(a[0]-b[0]); dx = min(dx, 1-dx)*width
    return math.hypot(dx, (a[1]-b[1])*height)


def path_length(points, width, height):
    return round(sum(planar_dist(a,b,width,height) for a,b in zip(points,points[1:])), 3)


def periodic_distance(mask, dx, dy):
    w = mask.shape[1]
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return distance_transform_edt(np.tile(~mask,(1,3)), sampling=(dy,dx))[:,w:2*w].astype(np.float32).copy()


class Grid:
    """Compact symmetric 8-neighbour graph, wrap X only, forbid diagonal corner cuts."""
    def __init__(self, valid, cost, width, height, zones=None):
        self.h,self.w = valid.shape
        self.width,self.height=width,height
        self.dx,self.dy=width/self.w,height/self.h
        self.cells=np.flatnonzero(valid.ravel()).astype(np.int32)
        self.id=np.full(valid.size,-1,np.int32)
        self.id[self.cells]=np.arange(len(self.cells),dtype=np.int32)
        self.id=self.id.reshape(valid.shape)
        y,x=np.divmod(self.cells,self.w)
        self.y,self.x=y,x
        starts=[];ends=[];weights=[]
        for oy,ox in [(0,1),(1,0),(1,1),(1,-1)]:
            ny=y+oy;nx=(x+ox)%self.w
            inside=ny<self.h; ny=np.minimum(ny,self.h-1)
            good=inside & valid[ny,nx]
            if ox and oy:
                good &= valid[y,nx]&valid[ny,x]
            if zones is not None:
                good &= zones[y,x]==zones[ny,nx]
                if ox and oy:
                    good &= (zones[y,nx]==zones[y,x])&(zones[ny,x]==zones[y,x])
            a=np.flatnonzero(good).astype(np.int32)
            b=self.id[ny[good],nx[good]]
            step=math.hypot(ox*self.dx,oy*self.dy)
            v=step*(cost[y[good],x[good]]+cost[ny[good],nx[good]])*.5
            starts.extend([a,b]); ends.extend([b,a]); weights.extend([v,v])
        self.graph=coo_matrix((np.concatenate(weights).astype(np.float32),
                     (np.concatenate(starts),np.concatenate(ends))),
                     shape=(len(y),len(y))).tocsr()
        _,self.component=connected_components(self.graph,directed=False)
        self.uvs=np.column_stack(((x+.5)/self.w,(y+.5)/self.h))
        self.xy=self.uvs*np.array([width,height])
    def uv(self,n):
        return [round(float(v),7) for v in self.uvs[n]]
    def nodes_at(self,mask):
        return self.id[mask & (self.id>=0)]
    def distance(self,a,bs):
        d=np.abs(self.xy[bs]-self.xy[a]);d[:,0]=np.minimum(d[:,0],self.width-d[:,0])
        return np.hypot(d[:,0],d[:,1])
    def nearest(self,uv,ids):
        if len(ids)==0: return None,float("inf")
        d=np.abs(self.uvs[ids]-uv);d[:,0]=np.minimum(d[:,0],1-d[:,0])
        d=np.hypot(d[:,0]*self.width,d[:,1]*self.height)
        k=int(np.argmin(d))
        return int(ids[k]),float(d[k])
    def search(self,a):
        return dijkstra(self.graph,directed=True,indices=a,return_predecessors=True)
    @staticmethod
    def unwind(a,b,pred):
        out=[int(b)]
        while out[-1]!=a:
            n=int(pred[out[-1]])
            if n<0: return None
            out.append(n)
        return out[::-1]
    def path(self,a,b):
        if self.component[a]!=self.component[b]:return None
        if a==b:return [int(a)]
        _,p=self.search(a)
        return self.unwind(a,b,p)


RANK={"capital":6,"city":5,"industrial_landmark":5,"town":4,"port":4,
      "restricted_port":4,"village":3,"outpost":2,"landmark":2,"farmstead":1}


def rank(site):
    return RANK.get(site["size_class"],2)


def port_site(site):
    k=site["kind"]
    return any(t in k for t in ("port","harbour","anchorage","pirate_seat","fishing_village",
                                 "platform_city","platform_hub","pilgrimage_complex"))


def road_style(nid,a,b):
    if nid in FORESTS:return "forest_corridor"
    if nid==1:return "mining_track"
    if nid==7:return "engineered_road" if min(rank(a),rank(b))>=3 else "industrial_track"
    if nid==8:
        r=min(rank(a),rank(b))
        return "trade_road" if r>=4 else "market_road" if r>=3 else "farm_track"
    if nid==9:return "cove_path"
    if nid==11:return "coastal_road"
    if nid==13:return "ceremonial_path" if "ancestral_shore" in (a["kind"],b["kind"]) else "basalt_road"
    return "local_path"


def land_pass(z,hydro,nation,sites,width,height,issues):
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation<255)&(hydro!=2)
    valid=land & ~np.isin(nation,[2,10,12,14])
    h,w=z.shape;dx,dy=width/w,height/h
    # Use land-only smoothed elevations so coastal depth does not look like a cliff.
    wt=gaussian_filter(land.astype(np.float32),.8,mode=("nearest","wrap"))
    zz=gaussian_filter(np.where(land,z,0.).astype(np.float32),.8,mode=("nearest","wrap"))/np.maximum(wt,1e-6)
    gy=np.gradient(zz,axis=0)/(dy*5280)
    gx=(np.roll(zz,-1,axis=1)-np.roll(zz,1,axis=1))/(2*dx*5280)
    grade=np.hypot(gx,gy)*100
    cost=1+np.minimum((grade/12)**2,120)+np.where(hydro==1,12,0)
    grid=Grid(valid,cost,width,height,nation)
    bynation={nid:grid.nodes_at(nation==nid) for nid in range(1,15)}
    groups=defaultdict(list)
    for s in sites:
        nid=s["nation_id"]
        if nid in (2,10,12,14):continue
        idx,delta=grid.nearest(s["uv"],bynation[nid])
        if idx is None or delta>MAX_SITE_SNAP_MI:
            issues.append({"site_id":s["id"],"reason":"no_same_nation_road_cell_near_site"})
            continue
        if delta>math.hypot(grid.dx,grid.dy)+1e-6:
            issues.append({"site_id":s["id"],"reason":"site_access_needs_local_survey","offset_mi":round(delta,3)})
        groups[(nid,int(grid.component[idx]))].append((s,idx))

    roads=[];edge_styles={};crossings={}; NETWORK_ORDER={
        "trade_road":5,"engineered_road":5,"market_road":4,"industrial_track":4,
        "forest_corridor":3,"mining_track":3,"coastal_road":3,
        "basalt_road":3,"ceremonial_path":3,"cove_path":2,"local_path":2,"farm_track":1}
    def add_road(a,b,path,style):
        if not path or len(path)<2:return
        rid=f"road-{len(roads)+1:04d}"
        points=[grid.uv(k) for k in path]
        max_grade=float(np.max(grade[grid.y[path],grid.x[path]]))
        roads.append(dict(id=rid,from_id=a["id"],to_id=b["id"],nation_id=a["nation_id"],
                          kind=style,points=points,length_mi=path_length(points,width,height),
                          max_grid_grade_pct=round(max_grade,1),
                          needs_grade_survey=max_grade>20,
                          status="provisional_corridor"))
        for u,v in zip(path,path[1:]):
            edge=tuple(sorted((u,v)));prev=edge_styles.get(edge)
            if prev is None or NETWORK_ORDER[style]>NETWORK_ORDER[prev]:edge_styles[edge]=style
            if hydro[grid.y[u],grid.x[u]]!=1 and hydro[grid.y[v],grid.x[v]]==1:
                crossings.setdefault(v,[]).append(rid)
            elif hydro[grid.y[v],grid.x[v]]!=1 and hydro[grid.y[u],grid.x[u]]==1:
                crossings.setdefault(u,[]).append(rid)
    print(f"Land: routing {len(groups)} occupied land components...",flush=True)
    for (nid,comp),members in groups.items():
        ordered=sorted(members,key=lambda r:(-rank(r[0]),r[0]["id"]))
        connected=[ordered[0]]
        for a,idx in ordered[1:]:
            # Prefer well-connected higher-ranking destinations, but let local
            # villages serve nearby farms. Rank hierarchy is soft, not a hard detour.
            bnodes=np.array([k for _,k in connected],np.int32)
            dist,pred=grid.search(idx)
            target=min(range(len(connected)),key=lambda j:
                       dist[bnodes[j]]*(1+.07*max(0,rank(a)-rank(connected[j][0]))))
            b,j=connected[target]
            path=grid.unwind(idx,j,pred)
            if path is None:
                issues.append({"site_id":a["id"],"reason":"road_unreachable"})
            else:add_road(a,b,path,road_style(nid,a,b))
            connected.append((a,idx))
    return grid,groups,roads,edge_styles,crossings,add_road,NETWORK_ORDER


def sea_pass(z,hydro,nation,sites,landgrid,groups,add_road,width,height,config,smoke,issues):
    h,w=z.shape;sw=min(SEA_WIDTH,w);sh=max(1,round(h*sw/w))
    # Conservative: if a coarse cell contains a fine land/lake cell, it is
    # excluded. Approaches through very narrow fjords are left for local survey.
    blocked=(z>0)|(nation>0)|(hydro==2)|~np.isfinite(z)
    land=resize(blocked.astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
    # Also preserve native nation mask land not visible in the settlement grid.
    if Path("world_nation_mask.npy").exists():
        orig=np.load("world_nation_mask.npy",allow_pickle=False)
        land |= resize((orig>0).astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
        del orig
    depth=resize(z.astype(np.float32),sw,sh,Image.Resampling.BILINEAR)
    yy,xx=np.ogrid[:sh,:sw];u=(xx+.5)/sw;v=(yy+.5)/sh
    void=config["void_exclusion"];cu,cv=map(float,void["uv"]);rx,ry=map(float,void["radius_uv"])
    if not(0<=cu<1 and 0<=cv<=1 and 0<rx<.5 and 0<ry<=1):raise ValueError("Invalid void_exclusion")
    dd=np.abs(u-cu);dd=np.minimum(dd,1-dd)
    # Inflate by half cell diagonal in normalized ellipse coordinates,
    # so full routing cells, not only centres, stay outside exclusions.
    pad=math.hypot(.5/sw/rx,.5/sh/ry)
    hazard=(dd/rx)**2+((v-cv)/ry)**2<=(1+pad)**2
    masks=[dict(kind="void_sea",**void)]
    for zone in smoke:
        a,b=map(float,zone["uv"]);r=float(zone["radius_mi"])
        if not(0<=a<1 and 0<=b<=1 and r>0):raise ValueError("Invalid smoke circle")
        delta=np.abs(u-a);delta=np.minimum(delta,1-delta)*width
        hazard |= delta**2+((v-b)*height)**2<=(r+math.hypot(width/sw,height/sh)/2)**2
        masks.append(dict(kind="smoke_circle",**zone))
    valid=~land & ~hazard
    coastal=periodic_distance(land,width/sw,height/sh)
    cost=1+.35*np.exp(-coastal/.45)+.25*np.exp(-np.maximum(-depth,0)/60)
    sea=Grid(valid,cost,width,height)
    # Candidate approaches are in open water just off a land cell. Search
    # across the seam with a tiled KD tree. No made-up dock line over land.
    if not len(sea.cells):raise ValueError("No safe sea cells")
    open_component=int(np.argmax(np.bincount(sea.component)))
    open_nodes=np.flatnonzero(sea.component==open_component).astype(np.int32)
    near=sea.nodes_at(coastal<=max(width/sw,height/sh)*2)
    near=near[sea.component[near]==open_component]
    if not len(near):raise ValueError("No accessible coastal water; inspect your masks")
    coords=sea.xy[near]
    tree=cKDTree(np.concatenate([coords+[-width,0],coords,coords+[width,0]]))
    def nearest_water(xy):
        d,k=tree.query(xy)
        return near[np.asarray(k)%len(near)],d
    gateways=[];port_lookup={};g_nodes={}
    def gateway(site,sea_node,landing=None,gap=0.):
        gid=f"gateway-{len(gateways)+1:03d}"
        g=dict(id=gid,site_id=site["id"],site_name=site["name"],nation_id=site["nation_id"],
            site_kind=site["kind"],approach_uv=sea.uv(sea_node),
            landing_uv=landing,approach_gap_mi=round(float(gap),3),
            status="provisional_approach_needs_harbour_survey")
        gateways.append(g);g_nodes[gid]=int(sea_node);port_lookup[site["id"]]=gid
        return g
    print("Sea: identifying coastal transfer points...",flush=True)
    comp_nodes=defaultdict(list)
    for n,c in enumerate(landgrid.component):comp_nodes[int(c)].append(n)
    # One coastal gateway per inhabited component, plus explicitly selected
    # ports/harbours and Upper Brythos / canal capital, if a coast can be reached.
    for (nid,c),members in groups.items():
        if not members:continue
        ids=np.asarray(comp_nodes[c],dtype=np.int32)
        sea_ids,d=nearest_water(landgrid.xy[ids])
        good=d<=MAX_LANDING_GAP_MI
        if not np.any(good):
            if any(rank(s)>=3 for s,_ in members):
                issues.append({"site_id":max(members,key=lambda k:rank(k[0]))[0]["id"],
                    "reason":"island_no_open_water_approach_at_planning_resolution"})
            continue
        ids=ids[good];sea_ids=sea_ids[good];d=d[good]
        explicit=[m for m in members if port_site(m[0]) or m[0]["kind"]=="canal_city"]
        if not explicit:explicit=[max(members,key=lambda k:rank(k[0]))]
        used=set()
        for s,node in explicit:
            # Find a viable landing on the same land component by weighted
            # road cost, not a straight line crossing a bay or another island.
            costs,pred=landgrid.search(node)
            j=int(np.argmin(costs[ids]+3*d))
            landing=int(ids[j]);sn=int(sea_ids[j])
            if sn in used:
                # Multiple sites sharing one approach use their existing
                # roads; keep one gateway rather than duplicate boat routes.
                continue
            used.add(sn)
            g=gateway(s,sn,landgrid.uv(landing),d[j])
            path=landgrid.unwind(node,landing,pred)
            add_road(s,dict(id=g["id"],kind="harbour_landing",size_class="port",
                            nation_id=nid),path,road_style(nid,s,s))
    for s in sites:
        if s["nation_id"] in (2,10) or s["kind"]=="foreign_port":
            if s["nation_id"]==10:
                sn,d=sea.nearest(s["uv"],open_nodes)
            else:
                sn,d=nearest_water(np.asarray(s["uv"])*[width,height]);sn=int(sn);d=float(d)
            if sn is not None and d<=MAX_LANDING_GAP_MI:
                gateway(s,sn,None,d)
            else:issues.append({"site_id":s["id"],"reason":"offshore_or_restricted_approach_requires_survey"})
    bynation=defaultdict(list)
    for g in gateways:bynation[g["nation_id"]].append(g)
    routes=[];links=set()
    def sea_distance(a,b):return planar_dist(a["approach_uv"],b["approach_uv"],width,height)
    def connected(a,b):return sea.component[g_nodes[a["id"]]]==sea.component[g_nodes[b["id"]]]
    def link(a,b,kind,cargo=None,note=None):
        key=tuple(sorted((a["id"],b["id"])))
        if key in links:return
        nodes=sea.path(g_nodes[a["id"]],g_nodes[b["id"]])
        if nodes is None:
            issues.append(dict(reason="no_safe_sea_route",from_id=a["id"],to_id=b["id"],kind=kind));return
        if len(nodes)<2:
            issues.append(dict(reason="shared_approach_needs_local_connection",from_id=a["id"],to_id=b["id"]));return
        links.add(key);pts=[sea.uv(n) for n in nodes]
        routes.append(dict(id=f"sea-{len(routes)+1:03d}",from_id=a["id"],to_id=b["id"],
          nations=[a["nation_id"],b["nation_id"]],kind=kind,cargo=cargo or [],
          note=note or "",points=pts,length_mi=path_length(pts,width,height),
          status="provisional_route_not_navigation_survey"))
    print("Sea: planning domestic ferry networks...",flush=True)
    # Sparse spanning networks; not a complete graph. Salt plains grouped
    # by pole rather than inventing a north/south domestic shipping lane.
    for nid,gs in bynation.items():
        if nid==12:continue
        subsets=defaultdict(list)
        for g in gs:
            key=(int(sea.component[g_nodes[g["id"]]]),
                 int(g["approach_uv"][1]>.5) if nid==1 else 0)
            subsets[key].append(g)
        for members in subsets.values():
            left=members[1:];joined=members[:1]
            while left:
                a,b=min(((a,b) for a in joined for b in left),key=lambda ab:sea_distance(*ab))
                style={1:"salt_shipping",7:"industrial_shipping",9:"crew_passage",10:"platform_ferry"}.get(nid,"ferry")
                link(a,b,style);left.remove(b);joined.append(b)
    print("Sea: planning international trade...",flush=True)
    def preferred(nid,kind,gs):
        if nid==9 and kind=="protected_trade":return [g for g in gs if g["site_kind"]=="pirate_seat"]
        if nid==1:return [g for g in gs if g["site_kind"]=="salt_export_port"] or gs
        if nid==7:return [g for g in gs if g["site_kind"] in ("naval_port","platform_city")] or gs
        if nid==8:return [g for g in gs if g["site_kind"] in ("export_port","canal_city")] or gs
        return [g for g in gs if "port" in g["site_kind"] or "harbour" in g["site_kind"]] or gs
    for req in config["trade"]:
        n,m=int(req["from"]),int(req["to"]);kind=req["kind"]
        if 14 in (n,m) or (12 in (n,m) and kind!="restricted"):raise ValueError("Trade rule conflicts with restricted territory")
        aa=preferred(n,kind,bynation[n]);bb=preferred(m,kind,bynation[m])
        pairs=[(a,b) for a in aa for b in bb if connected(a,b)]
        if not pairs:
            issues.append(dict(reason="trade_connection_unresolved",nation_ids=[n,m],kind=kind));continue
        # Compare actual sailing cost for a shortlist; an apparently close
        # port on the other side of a smoke exclusion may be much farther away.
        pairs.sort(key=lambda ab:sea_distance(*ab));best=None
        for a,b in pairs[:4]:
            if best is not None and sea_distance(a,b)>=best[0]:continue
            dist,_=sea.search(g_nodes[a["id"]]);d=float(dist[g_nodes[b["id"]]])
            if best is None or d<best[0]:best=(d,a,b)
        if best:link(best[1],best[2],kind,req.get("cargo"),req.get("note"))
    return gateways,routes,masks,land,hazard,sea


def merge_edges(grid,styles):
    # Deduplicate overlapping road corridors for future rendering.
    # Join same-style edges through degree-two vertices only.
    neighbors=defaultdict(set)
    for a,b in styles:neighbors[a].add(b);neighbors[b].add(a)
    remaining=set(styles);out=[]
    def edge(a,b):return tuple(sorted((a,b)))
    def extend(path,style):
        while len(neighbors[path[-1]])==2:
            nxt=next(iter(neighbors[path[-1]]-{path[-2]}));e=edge(path[-1],nxt)
            if e not in remaining or styles[e]!=style:break
            remaining.remove(e);path.append(nxt)
        return path
    while remaining:
        a,b=min(remaining);remaining.remove((a,b));style=styles[a,b]
        path=extend([a,b],style);path=extend(path[::-1],style)
        out.append(dict(kind=style,points=[grid.uv(n) for n in path]))
    return out


def render(nation,nations,sites,roads,gateways,routes,hazard,width,height,features):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    palette=np.full((256,3),to_rgb("#243d46"),dtype=np.float32)
    for n in nations:palette[int(n["id"])]=np.array(to_rgb(n["colour"]))*0.65+np.array([.12,.16,.18])*.35
    palette[255]=to_rgb("#a5a59b")
    road_col={"trade_road":("#ffe1a0",1.4),"engineered_road":("#ffd0a0",1.3),
       "market_road":("#e1b679",.95),"farm_track":("#d0b486",.5),
       "forest_corridor":("#d6edbc",.8),"mining_track":("#d4d4c6",.8)}
    sea_col={"protected_trade":("#ffc36e",1.6),"trade":("#8fe9ed",1.25),
       "restricted":("#c79bde",1.35),"pilgrimage":("#d7b6fa",1.1)}
    aspect=height/width
    def split(points):
        out=[];current=[]
        for u,v in points:
            if current and abs(current[-1][0]-u)>.5:
                pu,pv=current[-1];uu=u+(1 if pu>u else -1)
                border=1 if pu>u else 0
                cross=pv+(v*aspect-pv)*(border-pu)/(uu-pu)
                out.append(current+[(border,cross)])
                current=[(1-border,cross)]
            current.append((u,v*aspect))
        if len(current)>1:out.append(current)
        return out
    def collection(ax,rows,styles,default,zorder):
        groups=defaultdict(list)
        for r in rows:groups[r["kind"]].extend(split(r["points"]))
        for k,lines in groups.items():
            col,lw=styles.get(k,default)
            ax.add_collection(LineCollection(lines,colors=col,linewidths=lw,zorder=zorder,alpha=.82))
    def draw(name,limits=None,sea_visible=True):
        fig,ax=plt.subplots(figsize=(17,11),facecolor="#20282b")
        ax.imshow(palette[nation],extent=[0,1,aspect,0],interpolation="nearest")
        if sea_visible:
            rgba=np.zeros((*hazard.shape,4),np.float32);rgba[:,:,:3]=[.28,.12,.23];rgba[:,:,3]=hazard*.35
            ax.imshow(rgba,extent=[0,1,aspect,0],interpolation="nearest")
            collection(ax,routes,sea_col,("#6a9ead",.7),2)
        collection(ax,roads,road_col,("#d8c3a3",.8),3)
        for s in sites:
            u,v=s["uv"];r=rank(s)
            ax.scatter(u,v*aspect,s=30 if r>=5 else 12 if r>=4 else 5 if r>=3 else 2.5,
              marker="D" if s["manual"] else "o",c="#fff0c9",linewidths=0,zorder=4)
            if s["manual"] or s["kind"] in ("pirate_seat","foreign_port","platform_hub","pilgrimage_complex"):
                if limits and not (limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):continue
                ax.annotate(s["name"] if s["manual"] else s["kind"].replace("_"," ").title(),
                            (u,v*aspect),xytext=(4,4),textcoords="offset points",color="white",fontsize=7,zorder=6)
        for g in gateways:
            u,v=g["approach_uv"];ax.scatter(u,v*aspect,s=13,marker="^",c="#b1efff",linewidths=0,zorder=5)
        for f in features:
            if f["kind"]=="canal" and "points" in f:
                points=np.asarray(f["points"]);ax.plot(points[:,0],points[:,1]*aspect,c="#ff80d1",linestyle="--",lw=2,zorder=7)
        ax.set_xlim(limits[:2] if limits else (0,1))
        ax.set_ylim((limits[3],limits[2]) if limits else (aspect,0))
        ax.set_aspect("equal");ax.axis("off")
        ax.set_title("Pagurath — provisional transport plan" if sea_visible else "Khordall — land transport corridors",color="white")
        keys=[("#ffe1a0","Major roads"),("#d0b486","Minor roads"),("#d6edbc","Forest corridors"),
              ("#8fe9ed","Trade lanes"),("#ffc36e","Protected trade"),("#6a9ead","Local ferries"),
              ("#c79bde","Restricted access"),("#ff80d1","Unbuilt canal"),("#59374d","Provisional exclusion")]
        ax.legend(handles=[Line2D([0],[0],color=c,lw=2,label=n) for c,n in keys],
                  loc="upper center",bbox_to_anchor=(.5,-.02),ncol=5,fontsize=8)
        fig.savefig(name,dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)
    draw("preview_transport_world.png")
    yy,xx=np.where(nation==8)
    if len(xx):
        h,w=nation.shape
        draw("preview_transport_khordall.png",(max(0,xx.min()/w-.02),min(1,(xx.max()+1)/w+.02),
            max(0,yy.min()/h*aspect-.02),min(aspect,(yy.max()+1)/h*aspect+.02)),False)


def main():
    spec=importlib.util.spec_from_file_location("civilisation",Path("18_plan_civilisation.py"))
    if not Path("18_plan_civilisation.py").exists():raise FileNotFoundError("Keep beside 18_plan_civilisation.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    print("Loading approved settlement plan and terrain...",flush=True)
    plan=read(PLAN)
    if plan["coordinate_space"]!="raster_uv":raise ValueError("Expected raster UV plan")
    z,hydro,nation,nations,meta,width,height=m.load()
    if abs(width-plan["world_width_mi"])>1e-5 or abs(height-plan["world_height_mi"])>1e-5:
        raise ValueError("World scale has changed since settlement planning")
    if z.shape!=(plan["planning_height"],plan["planning_width"]):raise ValueError("Planning grid has changed")
    sites=plan["settlements"]
    config_path=Path("world_transport_rules.json")
    if not config_path.exists():write(config_path,DEFAULT)
    config=read(config_path)
    if config["coordinate_space"]!="raster_uv":raise ValueError("Expected raster UV transport rules")
    smoke=read("world_smoke_zones.json") if Path("world_smoke_zones.json").exists() else {}
    if smoke and smoke.get("coordinate_space")!="raster_uv":raise ValueError("Expected raster UV smoke zones")
    if not smoke.get("zones"):print("WARNING: only provisional Void Sea exclusion; other Smoke Circles not applied.",flush=True)
    issues=[]
    grid,groups,roads,styles,crossings,add_road,order=land_pass(z,hydro,nation,sites,width,height,issues)
    gateways,routes,masks,land,hazard,sea=sea_pass(z,hydro,nation,sites,grid,groups,add_road,width,height,config,smoke.get("zones",[]),issues)
    print("Merging duplicate road segments...",flush=True)
    segments=merge_edges(grid,styles)
    crossings=[dict(uv=grid.uv(n),road_ids=sorted(set(ids)),status="potential_river_crossing_needs_survey") for n,ids in crossings.items()]
    result=dict(version=1,coordinate_space="raster_uv",world_width_mi=width,world_height_mi=height,
        status="transport_preview_only",settlements=sites,terrain_features=plan.get("terrain_features",[]),
        roads=roads,road_segments=segments,gateways=gateways,shipping_routes=routes,
        bridge_candidates=crossings,exclusions=masks,issues=issues,
        wind_applied=False,smoke_zones_applied=bool(smoke.get("zones")),
        needs_survey=["canal entrances and cutting","harbour approaches","road grades and river crossings",
                      "forest canopy connections","Nori boardwalk spans","Watcher pilgrimage bridges",
                      "Smoke Circle boundaries and seasonal winds"])
    write(OUTPUT,result)
    write("world_transport_summary.json",dict(settlements=len(sites),roads=len(roads),unique_road_segments=len(segments),
        gateways=len(gateways),shipping_routes=len(routes),potential_river_crossings=len(crossings),
        issue_count=len(issues),issues=issues))
    print("Rendering previews...",flush=True)
    render(nation,nations,sites,segments,gateways,routes,hazard & ~land,width,height,plan.get("terrain_features",[]))
    print(f"Done: {len(roads)} road corridors, {len(gateways)} approaches, {len(routes)} shipping routes, {len(issues)} survey flags.",flush=True)
    print("No terrain, existing settlement plan or Foundry assets changed.",flush=True)


if __name__=="__main__":main()
