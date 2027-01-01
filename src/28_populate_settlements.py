"""Pagurath 28: infill the accepted canal city; generate settlement starter
districts and a lightweight Foundry atlas layer. No terrain/roads/shipping edits.
Run beside stages 24–27 in the Colab project. Output is a draft, not canon."""
import copy, hashlib, importlib.util, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

spec=importlib.util.spec_from_file_location("stage26","26_expand_trade_and_capital.py")
if not Path("26_expand_trade_and_capital.py").exists():raise FileNotFoundError("Run beside stage 26.")
S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
P,G=S.P,S.G
read,write=P.read,P.write
FT=5280.
DEFAULTS=dict(seed=88201,capital_infill_target_multiplier=1.85,capital_infill_reach_ft=155.,
    capital_infill_max_grade_pct=32.,capital_infill_spacing_ft=3.,
    settlement_max_grade_pct=22.,settlement_road_grade_pct=18.,
    starter_buildings={"capital":130,"city":100,"town":52,"port":36,"village":22,"farmstead":5,"outpost":8,
                       "industrial_landmark":12,"restricted_port":16},
    note="Starter districts only outside the bespoke canal capital; population, interiors and districts remain expandable.")
RULE="world_population_rules_v1.json"

def rng_for(seed,key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8],"little"))
def rectangle(c,t,w,d):
    c=np.asarray(c);t=np.asarray(t);n=np.array([-t[1],t[0]])
    return c+np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])@np.vstack((t*w/2,n*d/2))
def samples_on(paths,step):
    q=[];t=[];ids=[]
    for r in paths:
        p=np.asarray(r["points"],float)
        for a,b in zip(p,p[1:]):
            d=b-a;length=np.linalg.norm(d)
            if length<.001:continue
            n=max(1,math.ceil(length/step))
            q.extend(a+(np.arange(n)+.5)[:,None]/n*d);t.extend([d/length]*n);ids.extend([r["id"]]*n)
    return np.asarray(q),np.asarray(t),ids

class Terrain:
    def __init__(self,z,nation,hydro,scale):
        self.z=z;self.nation=nation;self.hydro=hydro;self.scale=scale
        self.native=None;self.hyd=None
        if Path("elevation_5ft.tif").exists():
            import rasterio
            self.native=rasterio.open("elevation_5ft.tif")
            if Path("hydro_mask.tif").exists():self.hyd=rasterio.open("hydro_mask.tif")
        self.mask=np.load("world_nation_mask.npy",mmap_mode="r",allow_pickle=False) if Path("world_nation_mask.npy").exists() else nation
    def close(self):
        if self.native:self.native.close()
        if self.hyd:self.hyd.close()
    def local(self,lo,hi,nid):
        # Local native windows avoid repeating entire world raster reads.
        u0,v0=np.maximum(0,lo/self.scale);u1,v1=np.minimum(1,hi/self.scale)
        def window(src):
            from rasterio.windows import Window
            h,w=src.height,src.width
            x0=max(0,int(u0*w)-3);x1=min(w,int(math.ceil(u1*w))+3)
            y0=max(0,int(v0*h)-3);y1=min(h,int(math.ceil(v1*h))+3)
            return src.read(1,window=Window(x0,y0,x1-x0,y1-y0),masked=True).astype(np.float32).filled(np.nan),h,w,y0,x0
        elev=window(self.native) if self.native else (self.z,*self.z.shape,0,0)
        hydro=window(self.hyd) if self.hyd else (self.hydro,*self.hydro.shape,0,0)
        def source(a,u,v,order):
            raster,h,w,y0,x0=a
            return map_coordinates(raster,[np.clip(v*h-.5-y0,0,raster.shape[0]-1),np.clip(u*w-.5-x0,0,raster.shape[1]-1)],order=order,mode="nearest")
        def sample(world):
            p=np.asarray(world,float)/self.scale;u,v=p[...,0],p[...,1]
            e=source(elev,u,v,1);hy=source(hydro,u,v,0)
            h,w=self.mask.shape
            pol=self.mask[np.clip((v*h).astype(int),0,h-1),np.clip((u*w).astype(int),0,w-1)]
            dry=(e>1)&np.isfinite(e)&(pol==nid)&(hy!=1)&(hy!=2)&(u>=u0)&(u<=u1)&(v>=v0)&(v<=v1)
            return e,dry
        return sample

class Lots:
    """Conservative raster collision mask. Every proposed footprint is also
    checked at 25 native DEM/hydro points, not only its centre."""
    def __init__(self,lo,hi,sample,step=4):
        self.lo=np.asarray(lo);self.step=step
        self.w,self.h=np.ceil((np.asarray(hi)-lo)/step).astype(int)+1
        self.mask=Image.new("L",(int(self.w),int(self.h)),0);self.sample=sample
    def pix(self,p):return (np.asarray(p)-self.lo)/self.step
    def reserve(self,p,pad=0):
        xy=[tuple(q) for q in self.pix(p)]
        d=ImageDraw.Draw(self.mask);d.polygon(xy,fill=255)
        if pad:d.line(xy+[xy[0]],fill=255,width=max(1,math.ceil(2*pad/self.step)))
    def road(self,p,width):
        xy=[tuple(q) for q in self.pix(p)]
        if len(xy)>1:ImageDraw.Draw(self.mask).line(xy,fill=255,width=max(1,math.ceil(width/self.step)+2),joint="curve")
    def place(self,c,t,w,d,maxgrade,pad):
        p=rectangle(c,t,w,d);xy=self.pix(p)
        if np.any(xy<1) or np.any(xy[:,0]>self.w-2) or np.any(xy[:,1]>self.h-2):return None
        # Check buffered mask using a small cropped raster for this rectangle.
        ext=pad/self.step+2;lo=np.floor(xy.min(axis=0)-ext).astype(int);hi=np.ceil(xy.max(axis=0)+ext).astype(int)
        lo=np.maximum(lo,0);hi=np.minimum(hi,[self.w-1,self.h-1])
        sh=tuple((hi-lo+1).astype(int));tile=Image.new("L",sh,0);dr=ImageDraw.Draw(tile)
        path=[tuple(q) for q in xy-lo];dr.polygon(path,fill=255)
        dr.line(path,fill=255,width=max(2,math.ceil(2*pad/self.step)+1))
        if np.any(np.asarray(tile)&np.asarray(self.mask.crop((lo[0],lo[1],hi[0]+1,hi[1]+1)))):return None
        n=np.array([-t[1],t[0]]);a,b=np.meshgrid(np.linspace(-.5,.5,5),np.linspace(-.5,.5,5))
        e,dry=self.sample(c+a[...,None]*t*w+b[...,None]*n*d)
        if not dry.all():return None
        grade=max(float(np.max(np.abs(np.diff(e,axis=0)))/(d/4)*100),float(np.max(np.abs(np.diff(e,axis=1)))/(w/4)*100))
        if grade>maxgrade:return None
        self.mask.paste(255,(lo[0],lo[1],hi[0]+1,hi[1]+1),tile)
        return p,grade

def densify(city,terrain,settings):
    city=copy.deepcopy(city);scale=terrain.scale
    old=city["building_footprints"];streets=city["street_reservations"];yards=city["shipyard_reservations"]
    f=float(np.clip(city["boatyard_summary"].get("proposed_dimensions_scale_factor",1),.25,1.5))
    road=[dict(id=s["id"],points=(np.asarray(s["points"])*scale).tolist(),width_ft=s.get("width_ft",15*f),kind=s["kind"]) for s in streets]
    access=[r for r in road if r["kind"] not in ("waterfront_promenade","bridge_approach")]
    q,t,ids=samples_on(access,10*f)
    if not len(q):raise ValueError("No accepted capital streets.")
    reach=settings["capital_infill_reach_ft"]*f;lo=q.min(axis=0)-reach-80*f;hi=q.max(axis=0)+reach+80*f
    # All existing footprints, reserved parcels, road strips, bridges and
    # canal are protected. Expand only along the already approved streets.
    sampler=terrain.local(lo,hi,8);lots=Lots(lo,hi,sampler,max(1.2,3*f))
    for b in old:lots.reserve(np.asarray(b["polygon_uv"])*scale,3*f)
    for y in yards:lots.reserve(np.asarray(y["footprint_uv"])*scale,4*f)
    for r in road:lots.road(r["points"],r["width_ft"]+3*f)
    for b in city["bridge_reservations"]:lots.road(np.asarray(b["points"])*scale,32*f)
    lots.road(np.asarray(city["canal_cut_uv"])*scale,city["canal_width_ft"]+8*f)
    rng=rng_for(settings["seed"],city["capital_id"]);tree=cKDTree(q)
    # Prefer compact courtyard clusters, retaining opportunities for small
    # plazas and service access. Jittered candidate positions, not a grid.
    stride=10*f;xx,yy=np.meshgrid(np.arange(lo[0],hi[0],stride),np.arange(lo[1],hi[1],stride))
    cand=np.c_[xx.ravel(),yy.ravel()]+rng.uniform(-stride*.49,stride*.49,(xx.size,2))
    dist,j=tree.query(cand)
    centre=np.asarray(city["centre_uv"])*scale;r=city["radius_mi"]*FT
    # Streets to waterfront are busiest; outward growth remains uneven.
    central=np.linalg.norm(cand-centre,axis=1)/max(r,1)
    score=dist/reach*.7+central*.18+rng.random(len(cand))*.95
    order=np.argsort(score);target=math.ceil(len(old)*(settings["capital_infill_target_multiplier"]-1))
    additions=[]
    axis=np.array(city["footprint_grid"]["axis_south"])
    bankdist=max(np.max(np.abs((np.asarray(y["footprint_uv"])*scale-centre)@axis)) for y in yards)
    for k in order:
        if len(additions)>=target:break
        c=cand[k];di=dist[k];ji=j[k]
        if di<14*f or di>reach:continue
        if abs((c-centre)@axis)<bankdist+23*f:continue
        # Retain occasional open courtyard pockets.
        if math.sin(c[0]*.013)*math.cos(c[1]*.016)>.73 and rng.random()<.7:continue
        th=rng.uniform(-.24,.24);tan=t[ji];tan=np.array([tan[0]*math.cos(th)-tan[1]*math.sin(th),tan[0]*math.sin(th)+tan[1]*math.cos(th)])
        w=float(rng.choice([18,22,26,30]))*f;d=float(rng.choice([24,29,34,40]))*f
        fit=lots.place(c,tan,w,d,settings["capital_infill_max_grade_pct"],settings["capital_infill_spacing_ft"]*f)
        if fit is None:continue
        p,grade=fit
        use=str(rng.choice(["row_housing","workshop","chandlery_market"],p=[.78,.15,.07]))
        additions.append(dict(id=f"capital-infill-{len(additions)+1:05d}",bank="south" if (c-centre)@axis>0 else "north",
            use=use,polygon_uv=(p/scale).tolist(),fronts_street_id=ids[ji],needs_terracing_review=grade>12,
            access_type="shared_court_or_alley_requires_local_design",proposed_storeys=int(rng.choice([2,3,4],p=[.46,.44,.10])) if use=="row_housing" else int(rng.choice([1,2])),
            status="proposed_infill_concept"))
    city["building_footprints"]=old+additions;city["version"]=3
    city["infill_audit"]=dict(previous_buildings=len(old),additional_buildings=len(additions),target_additional=target,total_buildings=len(old)+len(additions),
        preserved_private_boatyards=len(yards),preserved_bridges=len(city["bridge_reservations"]),preserved_streets=len(streets),note="Infill only; target may not fit, no occupied plots or terrain overwritten. Storeys and shared access provisional.")
    return city

def starter(site,terrain,settings,site_tree,own_index,global_roads):
    # Offshore settlements and authored/restricted landmarks are not moved or
    # filled with arbitrary terrestrial buildings. Keep their atlas markers.
    kind=site["kind"];size=site.get("size_class","");target=settings["starter_buildings"].get(size,0)
    if site.get("offshore") or kind in ("platform_city","platform_hub","platform_community") or site.get("restricted") or target==0:
        return [],[],"marker_only_special_site"
    rng=rng_for(settings["seed"],site["id"]);scale=terrain.scale;centre=np.asarray(site["uv"])*scale
    rad=min(970,max(100,math.sqrt(target)*53,site.get("footprint_radius_mi",.05)*FT*.60))
    lo=centre-rad-60;hi=centre+rad+60
    sample=terrain.local(lo,hi,site["nation_id"]);lots=Lots(lo,hi,sample,5)
    # Reuse nearby accepted land road segments as the starter's street spine.
    # Otherwise try short curved lanes around the authored centre.
    local=[]
    if global_roads is not None:
        rtree,mid,segments=global_roads
        for j in rtree.query_ball_point(centre,rad+100):
            a,b=segments[j]
            # Clip long segments to local area (parametric slab intersection).
            d=b-a;tl=0.;th=1.
            for i in range(2):
                if abs(d[i])<1e-9:
                    if a[i]<lo[i] or a[i]>hi[i]:tl,th=1,0;break
                else:
                    q0,q1=sorted([(lo[i]-a[i])/d[i],(hi[i]-a[i])/d[i]])
                    tl=max(tl,q0);th=min(th,q1)
            if tl<th:local.append(dict(id=f"accepted-{j}",points=[(a+tl*d).tolist(),(a+th*d).tolist()],width_ft=14,kind="accepted_road"))
    # Every new lane follows dry terrain and stays under a longitudinal grade
    # threshold. Select a curve near the authored anchor rather than force a
    # street into the water. Mark disconnected roads as conceptual.
    arms=[]
    for a in rng.permutation(np.arange(12)*math.pi/6):
        t=np.array([math.cos(a),math.sin(a)]);n=np.array([-t[1],t[0]])
        length=min(rad*.86,45+target*5)
        s=np.linspace(0,length,max(5,int(length/16)+1))
        pp=centre+s[:,None]*t+np.sin(s/max(length,1)*math.pi)[:,None]*n*rng.uniform(-length*.17,length*.17)
        e,dry=sample(pp);good=dry.copy();g=100*np.abs(np.diff(e))/np.linalg.norm(np.diff(pp,axis=0),axis=1)
        good[1:]&=g<=settings["settlement_road_grade_pct"]
        cut=np.flatnonzero(~good);k=int(cut[0]) if len(cut) else len(pp)
        if k>=3 and all(abs(np.dot(t,x[0]))<.86 for x in arms):
            arms.append((t,pp[:k]))
        if len(arms)>=min(4,max(2,target//20+1)):break
    for i,(tan,p) in enumerate(arms):
        local.append(dict(id=f"local-{i}",points=p.tolist(),width_ft=12 if size in ("farmstead","village","outpost") else 18,kind="starter_lane"))
    if not local:return [],[],"no_screened_local_access"
    for r in local:lots.road(r["points"],r["width_ft"])
    q,t,ids=samples_on(local,15)
    if not len(q):return [],[],"no_screened_local_access"
    tree=cKDTree(q);candidates=[]
    # Irregular roads and courtyard development near the site centre.
    for c,tan in zip(q,t):
        n=np.array([-tan[1],tan[0]])
        for sign in (-1,1):
            candidates.append(c+sign*n*rng.uniform(24,54)+tan*rng.uniform(-9,9))
            if target>10:candidates.append(c+sign*n*rng.uniform(60,90)+tan*rng.uniform(-14,14))
    rng.shuffle(candidates)
    candidates=np.asarray(candidates)
    distance=np.linalg.norm(candidates-centre,axis=1)
    ds,near=tree.query(candidates);_,owner=site_tree.query(candidates)
    order=np.argsort(distance/rad*.42+ds/100*.38+rng.random(len(candidates)))
    buildings=[]
    for k in order:
        if len(buildings)>=target:break
        if distance[k]>rad or owner[k]!=own_index:continue
        c=candidates[k];i=near[k];tan=t[i]
        a=rng.uniform(-.17,.17);tan=np.array([tan[0]*math.cos(a)-tan[1]*math.sin(a),tan[0]*math.sin(a)+tan[1]*math.cos(a)])
        w=float(rng.choice([20,25,30,35]));d=float(rng.choice([25,30,35,40,45]))
        fit=lots.place(c,tan,w,d,settings["settlement_max_grade_pct"],4)
        if fit is None:continue
        poly,grade=fit
        # A footprint's corners must also be allocated to its site's zone.
        if not np.all(site_tree.query(poly)[1]==own_index):continue
        use="workshop" if (kind in ("workshop_settlement","industrial_town","wind_workshop") or len(buildings)%7==0) else ("warehouse" if "port" in kind and len(buildings)%5==0 else "housing")
        buildings.append(dict(id=f"{site['id']}-house-{len(buildings)+1:04d}",use=use,polygon_uv=(poly/scale).tolist(),
            proposed_storeys=int(rng.choice([1,2],p=[.70,.30])) if size not in ("farmstead","outpost") else 1,
            needs_terracing_review=grade>12,status="starter_footprint_local_review"))
    roads=[dict(id=f"{site['id']}-{r['id']}",kind=r["kind"],width_ft=r["width_ft"],points=(np.asarray(r["points"])/scale).tolist()) for r in local if r["kind"]=="starter_lane"]
    return buildings,roads,"starter_district" if buildings else "no_screened_building_footprints"

def run(loader=None):
    plan=read("world_transport_plan_v9.json");civil=read("world_civilisation_plan_v10.json");city=read("world_canal_capital_v2.json")
    if plan["version"]!=9 or civil["version"]!=10 or city["version"]!=2:raise ValueError("Accept stages 26 and 27 first.")
    if not Path(RULE).exists():write(RULE,DEFAULTS)
    settings={**DEFAULTS,**read(RULE)}
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=(loader or G.load_terrain)(civil.get("planning_width",2560))
    scale=np.array([width,height])*FT
    assert np.allclose(scale, np.asarray(city["world_scale_mi"])*FT,atol=1)
    terrain=Terrain(z,nation,hydro,scale)
    del peak,avg,fine_land,fine_block
    try:
        print("Adding dense infill without moving existing capital buildings, road or boatyards...",flush=True)
        new=densify(city,terrain,settings)
        print(new["infill_audit"],flush=True)
        assert new["building_footprints"][:len(city["building_footprints"])]==city["building_footprints"]
        for k in ("street_reservations","shipyard_reservations","bridge_reservations","promenade_bridge_reservations"):assert new[k]==city[k]
        audit=read("world_freshwater_audit_v1.json") if Path("world_freshwater_audit_v1.json").exists() else {}
        water_by_id={q["site_id"]:q for q in audit.get("sites",[])}
        sites=civil["settlements"];coords=np.asarray([s["uv"] for s in sites])*scale;site_tree=cKDTree(coords)
        segments=[]
        for r in plan["road_segments"]:
            p=np.asarray(r["points"])*scale
            for a,b in zip(p,p[1:]):
                if abs(b[0]-a[0])>scale[0]*.5:continue
                # Sample long polylines into <= 100 ft segments for local search.
                n=max(1,int(math.ceil(np.linalg.norm(b-a)/100)))
                pp=a+(b-a)*np.linspace(0,1,n+1)[:,None];segments.extend(zip(pp,pp[1:]))
        if segments:
            segments=np.asarray(segments);mid=segments.mean(axis=1);global_roads=(cKDTree(mid),mid,segments)
        else:global_roads=None
        out=[]
        for i,s in enumerate(sites):
            if s["id"]==new["capital_id"]:
                buildings=new["building_footprints"];roads=new["street_reservations"];status="bespoke_capital"
            else:
                buildings,roads,status=starter(s,terrain,settings,site_tree,i,global_roads)
            # UV coords are kept in the atlas's elevation raster coordinate space.
            polygons=[p for b in buildings for p in b["polygon_uv"]]
            if polygons:
                a=np.asarray(polygons);bounds=np.r_[a.min(axis=0),a.max(axis=0)].tolist()
            else:bounds=[*s["uv"],*s["uv"]]
            out.append(dict(id=s["id"],name=s["name"],nation_id=s["nation_id"],kind=s["kind"],size_class=s.get("size_class"),uv=s.get("planned_city_centre_uv",s["uv"]),
                restricted=bool(s.get("restricted")),offshore=bool(s.get("offshore")) and status!="bespoke_capital",status=status,bounds_uv=bounds,
                freshwater_status=water_by_id.get(s["id"],{}).get("status","not_audited"),
                freshwater_distance_mi=water_by_id.get(s["id"],{}).get("same_island_distance_mi"),
                buildings=buildings,local_roads=roads))
            if (i+1)%50==0:print(f"  screened {i+1}/{len(sites)} settlements",flush=True)
        payload=dict(version=1,coordinate_space="elevation_raster_uv_top_left",world_scale_mi=[width,height],
            native_dem_used=terrain.native is not None,source_plans=["world_transport_plan_v9.json","world_civilisation_plan_v10.json","world_canal_capital_v2.json"],
            settlements=out,capital=dict(site_id=new["capital_id"],canal_cut_uv=new["canal_cut_uv"],canal_width_ft=new["canal_width_ft"],
                yards=new["shipyard_reservations"],bridges=new["bridge_reservations"],promenade_bridges=new["promenade_bridge_reservations"]),
            summary=dict(settlements=len(out),building_footprints=sum(len(q["buildings"]) for q in out),site_status=dict(Counter(q["status"] for q in out)),capital_infill=new["infill_audit"]),
            note="GM draft overlay; native Foundry documents created only by intentional per-building materialisation; no terrain excavation implied.")
        write("world_canal_capital_v3.json",new);write("pagurath-settlements.json",payload);write("world_population_summary_v1.json",payload["summary"])
        preview(new,terrain)
        print(json.dumps(payload["summary"],indent=2),flush=True)
    finally:terrain.close()

def preview(city,terrain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    scale=terrain.scale;c=np.asarray(city["centre_uv"])*scale;axis=np.asarray(city["footprint_grid"]["axis_east"]);south=np.asarray(city["footprint_grid"]["axis_south"])
    def loc(uv):
        p=np.asarray(uv)*scale-c
        return np.stack([p@axis,p@south],axis=-1)
    allp=np.concatenate([loc(b["polygon_uv"]) for b in city["building_footprints"]]);m=np.max(np.abs(allp),axis=0)*1.15;m=np.maximum(m,[1000,600])
    xx,yy=np.meshgrid(np.linspace(-m[0],m[0],1000),np.linspace(-m[1],m[1],800))
    pos=c+xx[...,None]*axis+yy[...,None]*south
    sampler=terrain.local(pos.reshape(-1,2).min(axis=0)-5,pos.reshape(-1,2).max(axis=0)+5,8)
    elev,dry=sampler(pos)
    g=np.nan_to_num(elev);gy,gx=np.gradient(g,2*m[1]/799,2*m[0]/999)
    shade=np.clip((.92+.4*gx+.3*gy)/np.sqrt(1+gx*gx+gy*gy),.38,1.13)
    rgb=np.clip(np.array([.74,.57,.37])*shade[...,None],0,1)
    # Dry mask also excludes mapped freshwater; in rendering it appears blue.
    rgb[~dry]=[.12,.28,.35]
    fig,ax=plt.subplots(figsize=(14,10),facecolor="#20282b");ax.imshow(rgb,extent=[-m[0],m[0],m[1],-m[1]])
    for s in city["street_reservations"]:
        p=loc(s["points"]);ax.plot(*p.T,c="#f1dcac",lw=.8,alpha=.8,zorder=3)
    for q in city["shipyard_reservations"]:
        ax.fill(*loc(q["footprint_uv"]).T,c="#bca17c",zorder=4);ax.fill(*loc(q["proposed_basin_uv"]).T,c="#21556a",zorder=5)
    cut=loc(city["canal_cut_uv"]);delta=cut[-1]-cut[0];normal=np.array([-delta[1],delta[0]])/np.linalg.norm(delta)*city["canal_width_ft"]/2
    ax.fill(*np.vstack([cut+normal,(cut-normal)[::-1]]).T,c="#245a70",zorder=4)
    for b in city["promenade_bridge_reservations"]:ax.fill(*loc(b["deck_polygon_uv"]).T,c="#edca88",zorder=7)
    old=[b for b in city["building_footprints"] if not b["id"].startswith("capital-infill-")]
    extra=[b for b in city["building_footprints"] if b["id"].startswith("capital-infill-")]
    for group,col in ((old,"#d7b587"),(extra,"#b27a49")):
        if group:ax.add_collection(PolyCollection([loc(b["polygon_uv"]) for b in group],facecolor=col,edgecolor="#513a2d",lw=.22,zorder=6))
    for b in city["bridge_reservations"]:ax.plot(*loc(b["points"]).T,c="#f9dfa9",lw=4,zorder=7)
    ax.set_xlim(-m[0],m[0]);ax.set_ylim(m[1],-m[1]);ax.set_aspect("equal");ax.axis("off")
    a=city["infill_audit"];ax.set_title(f"Khordall — denser organic capital\n{a['previous_buildings']:,} accepted buildings + {a['additional_buildings']:,} proposed infill",color="white",fontsize=17,pad=12)
    ax.legend(handles=[Line2D([0],[0],marker="s",ls="none",color="#d7b587",label="Existing plan"),Line2D([0],[0],marker="s",ls="none",color="#b27a49",label="Proposed infill"),Line2D([0],[0],c="#f1dcac",label="Preserved streets"),Line2D([0],[0],c="#21556a",label="Private basins")],loc="upper center",bbox_to_anchor=(.5,-.028),ncol=4)
    fig.savefig("preview_khordall_dense_capital_v3.png",dpi=160,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)
if __name__=="__main__":run()
