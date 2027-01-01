"""Pagurath stage 26: organically grown canal capital and expanded coastal trade.
Run beside the accepted stage 25 wraparound script and its outputs.
Does not edit original terrain, accepted stage 25 plans, or Foundry files.
"""
import importlib.util, json, math, copy
from pathlib import Path
from functools import lru_cache
from collections import Counter,defaultdict
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from PIL import Image

spec=importlib.util.spec_from_file_location("stage25","25_plan_canal_capital_wraparound.py")
if not spec or not Path("25_plan_canal_capital_wraparound.py").exists():
    raise FileNotFoundError("Keep this script beside 25_plan_canal_capital_wraparound.py.")
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
G=P.G
read,write=P.read,P.write
FT=5280.
RULE="world_organic_capital_trade_rules_v1.json"
DEFAULTS=dict(seed=2841,capital_map_radius_factor=2.18,city_coast_sprawl_factor=1.95,
    inland_core_radius_factor=1.13,coastal_growth_band_factor=.23,
    road_grid_step_ft=14.,building_grid_step_ft=5.5,
    minor_street_width_ft=12.,main_street_width_ft=23.,
    capital_street_preferred_grade_pct=8.,capital_street_steep_penalty=6.,
    local_trade_links_per_major_port=2,max_added_local_links=42,
    max_added_international_links=44,local_trade_max_mi=12.,
    interregional_deadlands_clearance_mi=1.5)
def local_len(p):
    return float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())

def organic_city(plan,z,nation,hydro,settings):
    city=copy.deepcopy(plan["canal_capital_plan"])
    scale=np.array(city["world_scale_mi"]);centre=np.array(city["centre_uv"])*scale
    axis=np.array(city["footprint_grid"]["axis_east"]);south=np.array(city["footprint_grid"]["axis_south"])
    r=city["radius_mi"];half=city["canal_width_ft"]/(FT*2)
    old_yards=city["shipyard_reservations"]
    if not old_yards:raise ValueError("Accepted capital has no private boatyards.")
    f=city["boatyard_summary"]["proposed_dimensions_scale_factor"]
    ft=f/FT
    margin=r*settings["capital_map_radius_factor"]
    rng=np.random.default_rng(settings["seed"])
    sampler,native,native_step=P.geometry_samples(z,nation,hydro,np.r_[(centre-2*margin)/scale,(centre+2*margin)/scale],scale)
    def uv(x,y):
        x,y=np.broadcast_arrays(x,y)
        return (centre+x[...,None]*axis+y[...,None]*south)/scale
    def loc(points):
        a=np.asarray(points)*scale-centre
        return np.stack((a@axis,a@south),axis=-1)
    cut=loc(city["canal_cut_uv"]);cut_length=abs(cut[1,0]-cut[0,0])
    # Construction footprint grid; actual DEM stays unchanged.
    n=max(401,min(1401,int(2*margin/(settings["building_grid_step_ft"]*ft))+1))
    t=np.linspace(-margin,margin,n);ds=t[1]-t[0];x,y=np.meshgrid(t,t)
    zz,dry=sampler(uv(x,y));dredge=(abs(x)<=cut_length/2)&(abs(y)<=half)
    dry &= ~dredge
    zg=np.nan_to_num(zz,nan=0.);gy,gx=np.gradient(gaussian_filter(zg,1.),ds*FT,ds*FT)
    grade=100*np.hypot(gx,gy)
    coast=distance_transform_edt(dry)*ds
    angle=np.arctan2(y,x);rough=1+.075*np.sin(5*angle+.4)+.06*np.cos(9*angle-1.3)
    core=(x*x+y*y)<(r*settings["inland_core_radius_factor"]*rough)**2
    # Narrow organic tendrils along the four natural harbour shores.
    # No invented land fill; arms taper where the coast climbs.
    arms=(abs(x)<r*settings["city_coast_sprawl_factor"])&(abs(x)>.52*r)&(abs(y)<.95*r)&(coast<r*settings["coastal_growth_band_factor"])
    urban=(core|arms)&dry&(abs(y)>half)
    # Preserve approved individual yard geometry, bridge decks and public promenade.
    fixed=[b for b in city["building_footprints"] if b.get("associated_boatyard_id")]
    assert len(fixed)==len(old_yards)
    streets=[s for s in city["street_reservations"] if s["kind"] in ("waterfront_promenade","boatyard_service_lane")]
    yard_occupied=np.zeros_like(dry)
    def reserve_polygon(mask,poly,pad=0.):
        q=np.asarray(poly);lo=np.maximum(0,np.floor((q.min(axis=0)-pad+margin)/ds).astype(int));hi=np.minimum(n-1,np.ceil((q.max(axis=0)+pad+margin)/ds).astype(int))
        if hi[0]<lo[0] or hi[1]<lo[1]:return
        # Yard and deck polygons are rectangular in the canal coordinate system.
        mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1]=True
    for q in old_yards:reserve_polygon(yard_occupied,loc(q["footprint_uv"]),2*ft)
    # Roads must stay on dry ground and clear every private boatyard.
    m=max(161,min(621,int(2*margin/(settings["road_grid_step_ft"]*ft))+1))
    rt=np.linspace(-margin,margin,m);rd=rt[1]-rt[0];rx,ry=np.meshgrid(rt,rt);rz,rl=sampler(uv(rx,ry))
    indices=np.clip(np.rint((rt+margin)/ds).astype(int),0,n-1)
    clear=~yard_occupied[np.ix_(indices,indices)]
    region=(rx*rx+ry*ry<(r*2.03)**2)&(abs(ry)>half+1*ft)
    rv=rl&clear&region
    rv[[0,-1],:]=False;rv[:,[0,-1]]=False
    rcoast=coast[np.ix_(indices,indices)]
    rgrade=grade[np.ix_(indices,indices)]
    # Grade and broad hills matter, plus a small deterministic field to avoid
    # uniform grid preference where the DEM is perfectly flat.
    rand=gaussian_filter(rng.random((m,m)),max(2,m*.021));rand=(rand-rand.min())/max(np.ptp(rand),1e-9)
    radial=np.hypot(rx,ry)/r
    cost=1+settings["capital_street_steep_penalty"]*(np.minimum(rgrade,65)/25.)**1.45+.36*rand
    cost+=np.maximum(0,radial-1.)*np.where(rcoast<.25*r,.7,4.)
    # Use existing tested grid & safe smoothing; add longitudinal grade cost
    # along each edge rather than making high coastal slopes impossible.
    grid=G.Grid(rv,cost,2*margin+rd,2*margin+rd)
    row=np.repeat(np.arange(len(grid.cells),dtype=np.int32),np.diff(grid.graph.indptr))
    col=grid.graph.indices;d=np.hypot((grid.x[row]-grid.x[col])*rd,(grid.y[row]-grid.y[col])*rd)
    dz=np.abs(rz[grid.y[row],grid.x[row]]-rz[grid.y[col],grid.x[col]])
    edge_grade=100*dz/np.maximum(d*FT,1e-8)
    grid.graph.data*=1+1.6*(np.minimum(edge_grade,100)/20.)**1.4
    del row,dz,d,edge_grade
    xy=np.c_[rt[grid.x],rt[grid.y]]
    kd=cKDTree(xy)
    def node_at(q,maxdist=.12):
        d,i=kd.query(q)
        return int(i) if d<=r*maxdist else None
    def to_record(name,kind,p,bank,raw=None):
        p=np.asarray(p,float)
        if len(p)<2:return None
        d=np.linalg.norm(np.diff(p,axis=0),axis=1)
        if d.sum()<2*ft:return None
        q=uv(p[:,0],p[:,1]);zp,ok=sampler(q)
        g=100*abs(np.diff(zp))/np.maximum(d*FT,.01)
        return dict(id=f"organic-street-{len(streets)+1:04d}",name=name,kind=kind,
            bank=bank,points=q.tolist(),max_sampled_along_grade_pct=round(float(np.nanmax(g)),2),
            needs_grading_review=bool(np.any(g>settings["capital_street_preferred_grade_pct"])),
            width_ft=settings["main_street_width_ft"] if kind in ("harbour_road","market_street","bridge_approach") else settings["minor_street_width_ft"],
            status="proposed_alignment_local_grade_and_terrace_review")
    # Road endpoint anchors: exact approved bridgehead connections and
    # rear service lane; organic sprawl starts only beyond the boatyard plots.
    bay_depth=max(abs(loc(q["footprint_uv"])[:,1]).max() for q in old_yards)+12*ft
    quarters=[];network_edges=set();connected_ids=set()
    @lru_cache(maxsize=12)
    def tree(a):
        return dijkstra(grid.graph,directed=True,indices=a,return_predecessors=True)
    def path(a,b):
        dist,pred=tree(a)
        if not np.isfinite(dist[b]):return None
        nodes=grid.unwind(a,b,pred)
        p=np.asarray(G.smooth_shipping(nodes,grid,rv,None,max(2*ft,rd*.40)))
        # G.Grid's uv represents pixel centres; map back to precise local xy.
        # No x wrap is possible (outermost columns are invalid).
        return (p-.5)*(2*margin+rd)
    def add(a,b,kind,bank):
        edge=tuple(sorted((a,b)))
        if a==b or edge in network_edges:return False
        p=path(a,b)
        if p is None:return False
        rec=to_record(("Harbour road" if kind=="harbour_road" else "Market street" if kind=="market_street" else "Neighbourhood lane"),kind,p,bank)
        if rec is None:return False
        streets.append(rec);network_edges.add(edge);connected_ids.update((a,b));return True
    for bank,sgn in (("north",-1),("south",1)):
        anchors=[];roots=[];selected=[]
        # Start at the three actual bridgeheads, then join the rear lane.
        for b in city["bridge_reservations"]:
            q=loc(b["points"]);a=q[np.argmax(sgn*q[:,1])]
            target=np.array([a[0],sgn*(bay_depth+5*ft)])
            bn=node_at(target,.15)
            if bn is None or sgn*xy[bn,1]<0:continue
            # keep short direct bridgehead link through the already reserved gap
            line=np.linspace(a,xy[bn],max(8,int(np.linalg.norm(a-xy[bn])/(2*ft))+1))
            _,ok=sampler(uv(line[:,0],line[:,1]));ij=np.clip(np.rint((line+margin)/ds).astype(int),0,n-1)
            if np.all(ok)&(~yard_occupied[ij[:,1],ij[:,0]]).all():
                rec=to_record(b["name"]+" approach","bridge_approach",line,bank)
                if rec:streets.append(rec)
            else:
                # Keep the accepted bridge approach where it was surveyed;
                # flag a connection that needs local design rather than cross a yard.
                city["issues"].append(dict(reason="organic_bridgehead_connection_needs_local_review",bank=bank,bridge_id=b["id"]))
            roots.append(bn);anchors.append(bn);selected.append(xy[bn]);connected_ids.add(bn)
        if not roots:raise ValueError("No organic street root on "+bank+" bank.")
        # Coastal quarters and inland market junctions. Targets are only hints:
        # actual anchors seek dry flatter land near coast and avoid prior hubs.
        candidates=np.flatnonzero((sgn*xy[:,1]>bay_depth+14*ft))
        cg=grade[np.clip(np.rint((xy[candidates,1]+margin)/ds).astype(int),0,n-1),np.clip(np.rint((xy[candidates,0]+margin)/ds).astype(int),0,n-1)]
        cc=rcoast[grid.y[candidates],grid.x[candidates]]
        def anchor(target,coastal=False):
            target=np.asarray(target);dist=np.linalg.norm(xy[candidates]-target,axis=1)/r
            good=dist<(.40 if coastal else .28)
            if coastal:good&=(cc<.32*r)&(cc>9*ft)&(abs(xy[candidates,0])>cut_length*.42)
            else:good&=(np.linalg.norm(xy[candidates],axis=1)<1.17*r)
            for a in selected:good&=np.linalg.norm(xy[candidates]-a,axis=1)>(.10*r if coastal else .12*r)
            if not np.any(good):return None
            score=dist**2+.08*(np.minimum(cg,70)/30)**2+(0.26*(cc/r-.08)**2 if coastal else 0)
            i=int(candidates[np.argmin(np.where(good,score,np.inf))])
            selected.append(xy[i]);anchors.append(i)
            return i
        coast_nodes=[]
        for side in (-1,1):
            for k in (.78,1.09,1.43,1.77):
                q=anchor([side*k*r,sgn*(.22+.06*np.sin(k*3))*r],True)
                if q is not None:coast_nodes.append((side,q));quarters.append(dict(bank=bank,side="west" if side<0 else "east",anchor_uv=uv(*xy[q]).tolist(),kind="harbour_neighbourhood"))
            for k in (1.02,1.42,1.78):
                q=anchor([side*k*r,sgn*.58*r],True)
                if q is not None:coast_nodes.append((side,q));quarters.append(dict(bank=bank,side="west" if side<0 else "east",anchor_uv=uv(*xy[q]).tolist(),kind="harbour_neighbourhood"))
        # Organic inland junctions, jittered concentric groups, not street rows.
        for rho,num in ((.43,6),(.72,8),(1.0,8)):
            for a in np.linspace(.18,math.pi-.18,num):
                a+=rng.uniform(-.10,.10);rr=rho*r*rng.uniform(.88,1.09)
                anchor([rr*np.cos(a),sgn*rr*np.sin(a)],False)
        # Link each coastal arm through its inner-most neighbourhood to the
        # nearest bridge root; then grow inland from the established network.
        connected=set(roots)
        for side in (-1,1):
            chain=sorted((q for s,q in coast_nodes if s==side),key=lambda i:abs(xy[i,0]))
            prev=min(roots,key=lambda k:abs(xy[k,0]-side*.5*r))
            for q in chain:
                if add(prev,q,"harbour_road",bank):connected.update((prev,q));prev=q
        remaining=set(anchors)-connected
        while remaining:
            nxt,pred=min(((q,p) for q in remaining for p in connected),key=lambda k:np.linalg.norm(xy[k[0]]-xy[k[1]]))
            if add(pred,nxt,"market_street" if np.linalg.norm(xy[nxt])<.76*r else "neighbourhood_lane",bank):
                connected.add(nxt)
            remaining.remove(nxt)
        # Cross-links form uneven blocks and short lanes around market nodes.
        for a in sorted(connected):
            near=sorted((b for b in connected if a!=b and (tuple(sorted((a,b))) not in network_edges)),key=lambda b:np.linalg.norm(xy[a]-xy[b]))
            for b in near[:2]:
                sep=np.linalg.norm(xy[a]-xy[b])
                if sep<.37*r and rng.random()<.66:add(a,b,"neighbourhood_lane",bank)
        # Short secondary lanes from existing main/market streets, to stagger
        # building blocks. No regular lattice of secondary streets.
        primary=[s for s in streets if s["bank"]==bank and s["kind"] in ("market_street","harbour_road")]
        for st in primary:
            p=loc(st["points"]);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            if d[-1]<.17*r:continue
            for v in np.arange(.1*r,d[-1]-.06*r,.15*r):
                q=np.array([np.interp(v,d,p[:,0]),np.interp(v,d,p[:,1])])
                i=min(len(p)-2,max(0,np.searchsorted(d,v)-1));tangent=p[i+1]-p[i]
                tangent/=max(np.linalg.norm(tangent),1e-10);normal=np.array([-tangent[1],tangent[0]])*rng.choice([-1,1])
                target=q+normal*r*rng.uniform(.08,.19)+tangent*r*rng.uniform(-.06,.06)
                a=node_at(q,.035);b=node_at(target,.05)
                if a is not None and b is not None and sgn*xy[b,1]>bay_depth+9*ft and np.linalg.norm(xy[b])<1.26*r:
                    add(a,b,"neighbourhood_lane",bank)
    # Convert roads to occupied strips at building-grid scale. Individual
    # lots face the local street; footprints can never overlap streets or yards.
    road_pixels=np.zeros_like(dry);road_wide=np.zeros_like(dry)
    def paint_line(mask,p):
        for a,b in zip(p,p[1:]):
            kk=max(2,int(np.linalg.norm(b-a)/ds*2)+1)
            q=a+(b-a)*np.linspace(0,1,kk)[:,None];ij=np.clip(np.rint((q+margin)/ds).astype(int),0,n-1)
            mask[ij[:,1],ij[:,0]]=True
    for s in streets:
        p=loc(s["points"])
        paint_line(road_wide if s["kind"] in ("harbour_road","market_street","bridge_approach","boatyard_service_lane") else road_pixels,p)
    road_dist=np.minimum(distance_transform_edt(~road_pixels)*ds-7*ft,distance_transform_edt(~road_wide)*ds-12*ft)
    blocked=yard_occupied|~dry|(road_dist<1.6*ft)|(abs(y)<half+2*ft)
    occupancy=blocked.copy();buildings=fixed.copy()
    # Terrain-adapted building footprints. Rectangles/occasional courtyards,
    # rotated to the nearest street tangent and with varied size and placement.
    def place(c,tangent,wid,dep,bank,usage,street_id):
        tangent=np.array(tangent);normal=np.array([-tangent[1],tangent[0]])
        corners=c+np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])@np.vstack((tangent*wid/2,normal*dep/2))
        lo=np.maximum(0,np.floor((corners.min(axis=0)-ds+margin)/ds).astype(int));hi=np.minimum(n-1,np.ceil((corners.max(axis=0)+ds+margin)/ds).astype(int))
        if np.any(hi<=lo):return False
        X=x[lo[1]:hi[1]+1,lo[0]:hi[0]+1]-c[0];Y=y[lo[1]:hi[1]+1,lo[0]:hi[0]+1]-c[1]
        cells=(abs(X*tangent[0]+Y*tangent[1])<=wid/2+ds*.68)&(abs(X*normal[0]+Y*normal[1])<=dep/2+ds*.68)
        occ=occupancy[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        if not cells.any() or np.any(occ&cells):return False
        # sample exact projected polygon, not just coarse occupancy
        a,b=np.meshgrid(np.linspace(-1,1,5),np.linspace(-1,1,5))
        pp=c+a[...,None]*tangent*wid/2+b[...,None]*normal*dep/2
        ev,ok=sampler(uv(pp[...,0],pp[...,1]))
        if not np.all(ok):return False
        if np.max(ev)-np.min(ev) > .65*min(wid,dep)*FT:return False
        occ[cells]=True
        buildings.append(dict(id=f"organic-building-{len(buildings)+1:05d}",bank=bank,use=usage,
            polygon_uv=uv(corners[:,0],corners[:,1]).tolist(),fronts_street_id=street_id,
            row=None,needs_terracing_review=bool((np.max(ev)-np.min(ev))/max(min(wid,dep)*FT,1)*100>12),
            status="concept_building_footprint"))
        return True
    # Seed the main commercial frontage first, then tightly packed side lanes.
    tiers={"boatyard_service_lane":0,"harbour_road":1,"market_street":2,"neighbourhood_lane":3,"bridge_approach":4}
    for st in sorted((s for s in streets if s["kind"] in tiers),key=lambda s:(tiers[s["kind"]],-local_len(loc(s["points"])))):
        p=loc(st["points"]);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        if d[-1]<20*ft:continue
        main=st["kind"]!="neighbourhood_lane"
        for side in (-1,1):
            dist=rng.uniform(12,27)*ft
            while dist<d[-1]-10*ft:
                wid=rng.uniform(25,48)*ft;dep=rng.uniform(30,58)*ft
                q=np.array([np.interp(dist,d,p[:,0]),np.interp(dist,d,p[:,1])])
                v0=max(0,dist-10*ft);v1=min(d[-1],dist+10*ft)
                tangent=np.array([np.interp(v1,d,p[:,0])-np.interp(v0,d,p[:,0]),np.interp(v1,d,p[:,1])-np.interp(v0,d,p[:,1])]);tangent/=max(np.linalg.norm(tangent),1e-10)
                normal=np.array([-tangent[1],tangent[0]])*side
                edge=(12 if main else 7)*ft
                c=q+normal*(edge+dep/2+rng.uniform(3,8)*ft)
                ij=np.clip(np.rint((c+margin)/ds).astype(int),0,n-1);cr=np.linalg.norm(c)/r
                iscoast=coast[ij[1],ij[0]]<.30*r and abs(c[0])>.60*r
                if abs(c[1])>bay_depth-4*ft and (cr<1.24 or iscoast) and rng.random()<(0.95 if cr<.87 else .78 if cr<1.18 else .67):
                    # modest orientation variation; buildings still face road
                    a=rng.uniform(-.13,.13);tan=np.array([tangent[0]*np.cos(a)-tangent[1]*np.sin(a),tangent[0]*np.sin(a)+tangent[1]*np.cos(a)])
                    use=rng.choice(["warehouse","chandlery_market","workshop","row_housing"],p=[.27,.30,.20,.23]) if main and (iscoast or abs(c[1])<.4*r) else rng.choice(["row_housing","workshop","chandlery_market"],p=[.77,.14,.09])
                    place(c,tan,wid,dep,st["bank"],str(use),st["id"])
                dist+=wid+rng.uniform(2,13)*ft
    # Infill behind the busiest street frontages: irregular courtyards and
    # backhouses within walking distance of a street. This avoids the sparse
    # ribbon development of a purely road-fronted model. Land/road/yard
    # occupancy and polygon checks are identical to those for frontage lots.
    samples=[];tangents=[];street_ids=[]
    for st in streets:
        if st["kind"] not in tiers or st["kind"]=="bridge_approach":continue
        p=loc(st["points"])
        for a,b in zip(p,p[1:]):
            length=np.linalg.norm(b-a)
            if length<1e-9:continue
            k=max(1,int(length/(12*ft)));q=a+(np.arange(k)+.5)[:,None]/k*(b-a)
            samples.extend(q);tangents.extend([((b-a)/length)]*k);street_ids.extend([st["id"]]*k)
    if samples:
        samples=np.asarray(samples);tangents=np.asarray(tangents);near=cKDTree(samples)
        # Jitter uniform points deterministically, with density declining
        # from central market and waterfront into the outer coast.
        stride=max(3,int(16*ft/ds));iy,ix=np.where(urban[::stride,::stride])
        c=np.c_[t[ix*stride],t[iy*stride]]+rng.uniform(-.48*stride*ds,.48*stride*ds,(len(ix),2))
        rng.shuffle(c)
        dist,indices=near.query(c)
        for q,di,j in zip(c,dist,indices):
            if di>78*ft or di<15*ft or abs(q[1])<bay_depth+9*ft:continue
            cr=np.linalg.norm(q)/r
            if rng.random()>(.85 if cr<.80 else .63 if cr<1.13 else .48):continue
            a=rng.uniform(-.32,.32);tan=tangents[j];tan=np.array([tan[0]*np.cos(a)-tan[1]*np.sin(a),tan[0]*np.sin(a)+tan[1]*np.cos(a)])
            wid=rng.uniform(18,32)*ft;dep=rng.uniform(23,43)*ft
            bank="north" if q[1]<0 else "south"
            if place(q,tan,wid,dep,bank,"row_housing",street_ids[j]):
                buildings[-1]["access_type"]="shared_court_or_alley_requires_local_design"
    # Urban footprint follows the constructed network rather than a circle.
    built=occupancy&~blocked
    # include approved boatyard parcels; add local street-side open space.
    occupied=built|yard_occupied|road_pixels|road_wide
    expanded=(distance_transform_edt(~occupied)*ds<31*ft)&dry&(abs(y)>half)
    north=expanded&(y<0);south_mask=expanded&(y>0)
    def runs(mask):
        out=[]
        for iy,row in enumerate(mask):
            q=np.diff(np.r_[False,row,False].astype(np.int8));a=np.flatnonzero(q==1);b=np.flatnonzero(q==-1)
            if len(a):out.append([iy,[[int(i),int(j)] for i,j in zip(a,b)]])
        return out
    for district,mask in zip(city["districts"],(north,south_mask)):
        district["footprint_row_runs_half_open"]=runs(mask)
        district["dry_area_mi2"]=round(mask.sum()*ds**2,5)
        district["needs_terracing_fraction"]=round(float(np.mean(grade[mask]>12)),3) if mask.any() else None
        if mask.any():district["elevation_range_ft"]=[round(float(np.min(zz[mask])),1),round(float(np.max(zz[mask])),1)]
    city["footprint_grid"]=dict(city["footprint_grid"],local_x_mi_first=float(t[0]),local_y_mi_first=float(t[0]),sample_spacing_mi=float(ds),shape=[n,n],native_dem_sampled=native,native_dem_min_cell_ft=round(native_step,2))
    city["street_reservations"]=streets;city["building_footprints"]=buildings;city["harbour_neighbourhoods"]=quarters
    city["version"]=2;city["status"]="organic_plan_concept_not_terrain_edit"
    city["former_circular_core_envelope_uv"]=city.pop("circular_envelope_uv",None)
    city["original_circular_core_radius_mi"]=r
    city["original_circular_core_diameter_mi"]=city["diameter_mi"]
    city["planned_urban_extent_mi"]=round(float(np.max(np.hypot(x[expanded],y[expanded]))),5) if expanded.any() else r
    city["planned_urban_extent_basis"]="maximum radial distance of developed land; irregular extent, not circular boundary"
    city["urban_growth_note"]="Irregular street-fronted clusters and harbour arms; circular core is a historical growth reference only, not a wall or city limit."
    city["organic_growth_audit"]=dict(unchanged_boatyards=len(old_yards),unchanged_major_bridges=len(city["bridge_reservations"]),
        other_buildings=len(buildings)-len(fixed),street_count=len(streets),harbour_neighbourhoods=len(quarters),
        dry_developed_area_mi2=round(expanded.sum()*ds**2,4),buildings_outside_former_circle=int(sum(np.linalg.norm(loc(b["polygon_uv"])[:-1].mean(axis=0))>r for b in buildings)))
    # Obsolete stage-25 row count no longer applies.
    city.pop("waterfront_row_counts",None)
    return city,(t,x,y,zz,dry,north,south_mask,grade,dredge,centre,axis,south,r,half,scale)

def expand_shipping(plan,z,nation,hydro,fine_block,env,base,settings):
    sea,valid,weather,smoke,*rest=P.route_graph(plan,z,nation,hydro,fine_block,env,base)
    dead=rest[-1];valid &= dead>=settings["interregional_deadlands_clearance_mi"]
    # Additional regional trade does not use the wraparound trunk as a shortcut.
    # Exact accepted international convoys retain their original polylines.
    valid[:,[0,-1]]=False
    closed=next(q for q in plan["exclusions"] if q["kind"]=="closed_southern_strait_lane")
    col0=int(closed["u"]*sea.w);y0=int(closed["v0"]*sea.h)
    valid[y0:,max(0,col0-1):min(sea.w,col0+2)]=False
    # Regional and local additions must use the correct customs stop where
    # touching the Khordall/Brythos/J'Harras strait. No new direct Tharras
    # service from either nation, and no traffic into Terras or Deadlands.
    coo=sea.graph.tocoo();ok=valid[sea.y,sea.x]
    good=ok[coo.row]&ok[coo.col]&valid[sea.y[coo.row],sea.x[coo.col]]&valid[sea.y[coo.col],sea.x[coo.row]]
    graph=coo_matrix((coo.data[good],(coo.row[good],coo.col[good])),shape=coo.shape).tocsr()
    rev=graph.T.tocsr();del coo,good
    gates={g["id"]:g for g in plan["gateways"]}
    def node(g):
        u,v=g["approach_uv"];j=min(sea.h-1,int(v*sea.h));i=min(sea.w-1,int(u*sea.w))
        k=int(sea.id[j,i])
        return k if k>=0 and valid[j,i] else None
    gd={k:node(g) for k,g in gates.items()}
    seat=next(g["id"] for g in gates.values() if g["site_kind"]=="pirate_seat")
    west,east=sorted(plan["canal_survey"]["gateway_ids"],key=lambda k:gates[k]["approach_uv"][0])
    accepted=plan["shipping_routes"];existing={frozenset((r["from_id"],r["to_id"])) for r in accepted}
    majors={"salt_export_port","salt_mine_camp","timber_harbour","naval_port","export_port","wind_trade_port","platform_hub","saheer_port","pirate_harbour","pirate_seat"}
    public={"salt_export_port","salt_mine_camp","timber_harbour","tree_community","naval_port","fishing_village","workshop_settlement","industrial_town","obsidian_mine","export_port","crofter_village","market_town","wind_trade_port","platform_hub","platform_community","saheer_port","pirate_harbour","pirate_seat","crew_cove"}
    by=defaultdict(list)
    for k,g in gates.items():
        if gd[k] is not None and g["site_kind"] in public and g["nation_id"] not in (2,12,14):by[g["nation_id"]].append(k)
    scale=np.array([sea.width,sea.height])
    def dist(a,b):return float(np.linalg.norm((np.array(gates[a]["approach_uv"])-gates[b]["approach_uv"])*scale))
    @lru_cache(maxsize=8)
    def tree(k,reversed=False):
        return dijkstra(rev if reversed else graph,directed=True,indices=gd[k],return_predecessors=True)
    @lru_cache(maxsize=100)
    def leg(a,b):
        if gd.get(a) is None or gd.get(b) is None:return None
        ds,pr=tree(a)
        if not np.isfinite(ds[gd[b]]):return None
        path=sea.unwind(gd[a],gd[b],pr)
        pts=G.smooth_shipping(path,sea,valid,None,.16)
        if len(pts)<2:return None
        pts[0]=gates[a]["approach_uv"];pts[-1]=gates[b]["approach_uv"]
        ys,xs=G.sample_route_cells(pts,sea)
        if not np.all(valid[ys,xs]):return None
        return pts,[sea.uv(k) for k in path],float(ds[gd[b]])
    additions=[];attempts=[];used=Counter()
    def create(a,b,cargo,kind,via=()):
        pair=frozenset((a,b))
        if a==b or pair in existing or gd.get(a) is None or gd.get(b) is None:return False
        # No coast-to-coast bypass of the accepted customs and international convoy.
        n1,n2=gates[a]["nation_id"],gates[b]["nation_id"]
        if {n1,n2} in ({7,11},{8,11}):return False
        if n1!=n2 and {n1,n2}<={7,8,9} and seat not in (a,b,*via):return False
        stops=[a,*[v for v in via if v not in (a,b)],b]
        def direction(seq):
            p=[];raw=[];eff=0.
            for aa,bb in zip(seq,seq[1:]):
                result=leg(aa,bb)
                if result is None:return None
                q,r,c=result;p.append(q);raw.append(r);eff+=c
            return P.join(*p),P.join(*raw),eff
        out=direction(stops);back=direction(stops[::-1])
        if out is None or back is None:return False
        pts,raw,eff=out;ret,rr,be=back
        l=P.path_len(pts,scale);lr=P.path_len(ret,scale)
        if kind=="coastal_trade" and max(l,lr)>settings["local_trade_max_mi"]:return False
        sy,sx=G.sample_route_cells(pts,sea);ry,rx=G.sample_route_cells(ret,sea)
        assert valid[sy,sx].all() and valid[ry,rx].all()
        audit={}
        for nm,field in weather.items():
            qa,qb=float(np.max(field[sy,sx])),float(np.max(field[ry,rx]));th=env.rules["plume_block_threshold"]
            audit[nm]=dict(outward_peak=round(qa,3),return_peak=round(qb,3),outward_weather_hold=qa>=th,return_weather_hold=qb>=th,outward_smoke_caution=qa>=.30,return_smoke_caution=qb>=.30)
        customs=(n1!=n2 and seat in stops and {n1,n2}<={7,8,9})
        record=dict(id=f"sea-expanded-{len(additions)+1:03d}",from_id=a,to_id=b,nations=[n1,n2],kind=kind,cargo=cargo,
            points=pts,return_points=ret,raw_grid_points=raw,raw_return_grid_points=rr,length_mi=round(l,3),return_length_mi=round(lr,3),
            raw_grid_length_mi=round(P.path_len(raw,scale),3),raw_return_grid_length_mi=round(P.path_len(rr,scale),3),
            outward_weighted_miles=round(eff,3),return_weighted_miles=round(be,3),uses_proposed_canal=False,return_uses_proposed_canal=False,
            pirate_customs_required=customs,pirate_customs_gateway_id=seat if customs else None,customs_stop_uv=gates[seat]["approach_uv"] if customs else None,
            customs_stop_site_id=gates[seat]["site_id"] if customs else None,
            ordered_gateway_ids=stops,return_gateway_ids=stops[::-1],via_gateway_ids=stops[1:-1],weather_scenarios=audit,
            weather_hold_in=[k for k,v in audit.items() if v["outward_weather_hold"] or v["return_weather_hold"]],
            weather_caution_in=[k for k,v in audit.items() if v["outward_smoke_caution"] or v["return_smoke_caution"]],
            outward_max_smoke_exposure=round(float(np.max(smoke[sy,sx])),3),return_max_smoke_exposure=round(float(np.max(smoke[ry,rx])),3),
            status="proposed_regular_coastal_or_export_service",traffic_class="regular_freight" if kind=="regional_trade" else "local_cargo_and_passenger",
            note="New proposed service between existing coastal gateways; weather closure rules retained; no new settlement.")
        additions.append(record);existing.add(pair);used[a]+=1;used[b]+=1
        return True
    # Cargo networks based on the established national economies. Forest
    # trade with Tharras via Brythos transfer onto the preserved canal convoy.
    contracts=[
      (3,4,["timber","woodcraft"],1),(3,5,["timber","woodcraft"],1),(3,6,["timber","woodcraft"],1),
      (4,5,["timber","woodcraft"],1),(4,6,["timber","woodcraft"],1),(5,6,["timber","woodcraft"],2),
      (3,7,["timber","manufactured_goods"],2),(4,7,["timber","manufactured_goods"],2),
      (5,7,["shipbuilding_timber","manufactured_goods"],3),(6,7,["shipbuilding_timber","manufactured_goods"],3),
      (7,8,["grain","preserved_fish","manufactured_goods"],3),
      (7,9,["naval_supplies","customs_provisions"],2),(8,9,["grain","goat_products"],2),
      (8,10,["grain","seaweed","fish"],3),(1,10,["salt","dried_seaweed"],2),
      (1,8,["salt","grain"],3),(1,7,["salt","manufactured_goods"],2),
      (1,11,["salt","preserved_fish"],2),(11,13,["fish","algae_lamps","volcanic_stone"],3),
      (1,13,["salt","volcanic_stone"],1),
    ]
    # Saheer trade through Tharras remains provisional and uses existing ports.
    for n1,n2,cargo,limit in contracts:
        if sum(r["kind"]=="regional_trade" for r in additions)>=settings["max_added_international_links"]:break
        pairs=[(a,b) for a in by[n1] for b in by[n2] if gates[a]["site_kind"] in majors and gates[b]["site_kind"] in majors]
        pairs.sort(key=lambda p:dist(*p)+1.5*(used[p[0]]+used[p[1]]))
        got=0
        for a,b in pairs[:24]:
            if got>=limit or sum(r["kind"]=="regional_trade" for r in additions)>=settings["max_added_international_links"]:break
            via=(seat,) if {n1,n2}<={7,8,9} else ()
            if create(a,b,cargo,"regional_trade",via):got+=1
        if got<limit:attempts.append(dict(nations=[n1,n2],requested=limit,added=got,reason="existing links, inaccessible approaches or hazard screen limited additions"))
    # Feeder freight to validated ports: several nearby secondary harbours
    # per major hub, including the expanded eastern Tharras terminus.
    cargo_by={1:["salt","supplies"],3:["timber"],4:["timber"],5:["timber"],6:["timber"],7:["industrial_goods","fish"],8:["grain","goat_products"],9:["provisions","salvage"],10:["seaweed","fish"],11:["fish","algae_lamps"],13:["volcanic_stone","fish"]}
    major_ids={k for k,g in gates.items() if g["site_kind"] in majors}
    major_ids.add(plan["canal_convoy_audit"]["ordered_stops"]["tharras_gateway_id"])
    localcount=0
    # Interleave regions so the large early Khordall network cannot consume
    # the entire feeder budget before Tharras and J'Harras are considered.
    order=[11,9,8,7,10,13,5,6,3,4,1]
    hub_lists={n:sorted((k for k in by[n] if k in major_ids),key=lambda k:(-used[k],k)) for n in order}
    for round_i in range(max((len(v) for v in hub_lists.values()),default=0)):
        for n in order:
            hubs=hub_lists[n];ks=by[n]
            if round_i>=len(hubs) or localcount>=settings["max_added_local_links"]:continue
            a=hubs[round_i];count=0
            for b in sorted((q for q in ks if q!=a),key=lambda b:dist(a,b)):
                if dist(a,b)>settings["local_trade_max_mi"] or count>=settings["local_trade_links_per_major_port"] or localcount>=settings["max_added_local_links"]:break
                if create(a,b,cargo_by.get(n,["local_supplies"]),"coastal_trade"):count+=1;localcount+=1
    return additions,dict(new_regional_routes=sum(r["kind"]=="regional_trade" for r in additions),
        new_coastal_routes=localcount,old_routes_retained=len(accepted),unfilled_contracts=attempts,
        safety="Each newly generated direction sampled against sea-only mask, fixed smoke/void, northern exclusion, closed southern strait and Deadlands standoff. Existing convoys retained exactly.",
        traffic_model="Qualitative proposed regular freight and local feeder services; no invented ship counts.")

def render_city(city,state,settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection,LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    t,x,y,z,dry,north,southmask,grade,dredge,centre,axis,south,r,half,scale=state
    def loc(q):
        a=np.asarray(q)*scale-centre
        return np.stack((a@axis,a@south),axis=-1)
    m=t[-1];norm=np.clip((z-np.nanmin(z))/max(np.nanmax(z)-np.nanmin(z),1),0,1)
    gy,gx=np.gradient(np.nan_to_num(z),(t[1]-t[0])*FT,(t[1]-t[0])*FT)
    shade=np.clip((.87+.38*gx+.25*gy)/np.sqrt(1+gx*gx+gy*gy),.30,1.14)
    rgb=np.clip((np.array([.74,.56,.34])[None,None,:]+.12*norm[:,:,None])*shade[:,:,None],0,1)
    rgb[~dry]=[.12,.29,.36];rgb[dredge]=[.12,.32,.42]
    built=north|southmask;rgb[built]=.51*rgb[built]+.49*np.array([.78,.65,.46])
    fig,ax=plt.subplots(figsize=(14,10),facecolor="#20282b")
    ax.imshow(rgb,extent=[-m,m,m,-m],interpolation="bilinear")
    levels=np.arange(50,np.nanmax(z)+1,50)
    if len(levels):ax.contour(x,y,np.ma.masked_where(~dry,z),levels=levels,colors="#573c27",linewidths=.42,alpha=.35)
    for s in city["street_reservations"]:
        p=loc(s["points"]);color="#f3dfb5" if not s["needs_grading_review"] else "#dbab80"
        major=s["kind"] in ("harbour_road","market_street","bridge_approach","boatyard_service_lane")
        ax.plot(*p.T,c=color,lw=1.65 if major else .82,ls="-" if not s["needs_grading_review"] else "--",zorder=3,solid_capstyle="round")
    for q in city["shipyard_reservations"]:
        ax.add_patch(Polygon(loc(q["footprint_uv"]),facecolor="#c6b08b",edgecolor="#e9ce9b",lw=.45,zorder=4))
        ax.add_patch(Polygon(loc(q["proposed_basin_uv"]),facecolor="#275e70",edgecolor="#b3d8d2",lw=.55,zorder=4.5))
    colors={"warehouse":"#8c593b","chandlery_market":"#b4784d","workshop":"#a06f4c","row_housing":"#d4ae79","shipyard_workshop":"#624a3d"}
    b=city["building_footprints"]
    ax.add_collection(PolyCollection([loc(q["polygon_uv"]) for q in b],facecolors=[colors.get(q["use"],"#c7a575") for q in b],edgecolor="#533f2e",linewidth=.21,zorder=5))
    for q in city["promenade_bridge_reservations"]:
        ax.add_patch(Polygon(loc(q["deck_polygon_uv"]),facecolor="#efc982",edgecolor="#927447",lw=.2,zorder=6))
    for q in city["bridge_reservations"]:
        p=loc(q["points"]);ax.plot(*p.T,c="#634d38",lw=6,zorder=6);ax.plot(*p.T,c="#f5dbab",lw=3.8,zorder=7)
    cut=loc(city["canal_cut_uv"]);ax.plot(*cut.T,c="#83c4cc",lw=1,ls=":",zorder=4.2)
    for p,name,sgn in ((cut[0],"West harbour",-1),(cut[-1],"East harbour",1)):
        ax.annotate(name,p,xytext=(sgn*20,-16),textcoords="offset points",ha="right" if sgn<0 else "left",color="#eff7ef",weight="bold",fontsize=10,arrowprops=dict(arrowstyle="-",color="#b9dfe1"),zorder=9,
            bbox=dict(facecolor="#173c49",alpha=.8,pad=2,edgecolor="none"))
    # Tight view with room for newly grown coastline neighbourhoods.
    ax.set_xlim(-m,m);ax.set_ylim(.77*m,-.77*m);ax.set_aspect("equal");ax.axis("off")
    north_vector=np.array([-axis[1],-south[1]])
    q=np.array([-.89*m,-.64*m]);ax.annotate("N",xy=q+.12*m*north_vector,xytext=q,color="white",ha="center",arrowprops=dict(arrowstyle="-|>",color="white",lw=1.35))
    d=.25 if r>.25 else .05;ax.plot([-.9*m,-.9*m+d],[.66*m,.66*m],c="white",lw=3)
    ax.text(-.9*m+d/2,.64*m,f"{d:.2f} mi",color="white",ha="center",va="bottom",fontsize=9)
    ax.set_title(f"Khordall — organically grown canal capital\n{len(city['shipyard_reservations'])} private boatyards • {len(city['bridge_reservations'])} bridges • harbour-side neighbourhoods",color="white",fontsize=16,pad=15)
    ax.legend(handles=[Line2D([0],[0],c="#f3dfb5",lw=2,label="Street / market road"),
      Line2D([0],[0],c="#dbab80",ls="--",label="Grade review"),
      Line2D([0],[0],marker="s",ls="None",c="#d4ae79",label="Housing and workshops"),
      Line2D([0],[0],marker="s",ls="None",c="#275e70",label="Private berth"),
      Line2D([0],[0],c="#f5dbab",lw=4,label="Canal bridge")],loc="upper center",bbox_to_anchor=(.5,-.03),ncol=3,fontsize=9)
    fig.savefig("preview_khordall_organic_capital_v2.png",dpi=190,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def render_world(plan,z,nation,nations,env,settings,settlement_only=False,zoom=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    from matplotlib.colors import to_rgb
    w,h=plan["world_width_mi"],plan["world_height_mi"];aspect=h/w
    pw=min(z.shape[1],2100);ph=round(pw*aspect)
    zz=G.resize(z,pw,ph,Image.Resampling.BILINEAR);nn=G.resize(nation,pw,ph,Image.Resampling.NEAREST)
    land=zz>0;pal=np.tile(to_rgb("#ad9b88"),(256,1))
    for n in nations:pal[int(n["id"])]=to_rgb(n["colour"])
    gy,gx=np.gradient(gaussian_filter(np.where(land,zz,0),1),h/ph*FT,w/pw*FT)
    shade=np.clip((.79+.42*gx+.42*gy)/np.sqrt(1+gx*gx+gy*gy),.29,1.1)
    rgb=np.clip(pal[nn]*shade[:,:,None]+.045,0,1)
    water=np.array([.12,.23,.28])[None,None,:]*(1-.32*np.clip(-zz/5000,0,1)[:,:,None])
    rgb=np.where(land[:,:,None],rgb,water)
    fig,ax=plt.subplots(figsize=(17,12) if zoom is None else (12,10),facecolor="#20282b")
    ax.imshow(rgb,extent=[0,1,aspect,0])
    if not settlement_only:
        core,r=env.base.fields(pw,ph);void=env.void_mask(pw,ph)&~land
        overlay=np.zeros((ph,pw,4));overlay[:,:,:3]=[.64,.23,.49];overlay[:,:,3]=np.maximum(.56*r,.28*void)
        overlay[core,:3]=[.87,.23,.22];overlay[core,3]=.68;ax.imshow(overlay,extent=[0,1,aspect,0])
        wu,wv=np.meshgrid(np.linspace(.025,.975,24),np.linspace(.035,.965,18));a,b=env.sample(wu,wv);strength=np.hypot(a,b)
        fac=.022*np.clip(strength/env.wind_ref,.2,1.4)/np.maximum(strength,1e-8)
        m=~land[(wv*ph).astype(int),(wu*pw).astype(int)]
        ax.quiver(wu[m],wv[m]*aspect,(a*fac)[m],(b*fac)[m],angles="xy",scale_units="xy",scale=1,color="#d4e6e5",alpha=.20,width=.0009,zorder=2)
        for c in env.vents:
            u,v=c["uv"];ax.scatter(u,v*aspect,s=20,marker="x",c="#ffafa1",zorder=6)
            ax.annotate(c["name"].replace("Smoke Circle","Circle"),(u,v*aspect),xytext=(4,-9),textcoords="offset points",color="#ffcfbd",fontsize=7,zorder=6)
        cu,cv=settings["no_travel_zone_uv"];ru,rv=settings["no_travel_zone_radii_uv"]
        ax.add_patch(Ellipse((cu,cv*aspect),2*ru,2*rv*aspect,facecolor="#965052",edgecolor="#f2a49a",alpha=.54,ls="--",lw=1.3,zorder=2.5))
        ax.text(cu,cv*aspect,"Northern no-travel zone",ha="center",va="center",color="#f4cdd5",fontsize=9,zorder=3)
    def split(p):
        chunks=[];cur=[]
        for u,v in p:
            y=v*aspect
            if cur and abs(cur[-1][0]-u)>.5:
                pu,pv=cur[-1];uu=u+(1 if pu>u else -1);border=1 if pu>u else 0
                yy=pv+(y-pv)*(border-pu)/(uu-pu);chunks.append(cur+[(border,yy)]);cur=[(1-border,yy)]
            cur.append((u,y))
        if len(cur)>1:chunks.append(cur)
        return chunks
    # Major and minor roads as actual stored routes; no direct straight chords.
    roadstyles={"forest_corridor":("#d5edae",.8),"major_road":("#f2d29a",1.05),"minor_road":("#c3ad85",.55),"steep_track":("#e6ae88",.6)}
    for k in set(r["kind"] for r in plan["road_segments"]):
        col,lw=roadstyles.get(k,("#d3bb8e",.55))
        ax.add_collection(LineCollection([s for r in plan["road_segments"] if r["kind"]==k for s in split(r["points"])],colors=col,linewidths=lw,alpha=.78 if settlement_only else .49,zorder=4))
    if not settlement_only:
        categories=[
            ("ferry",("#75a9b2",.7,.55)),("coastal",("#74c2c6",1.15,.79)),
            ("regional",("#90e1e4",1.6,.87)),("convoy",("#ffcd80",2.9,.98)),("restricted",("#bdacd7",1.1,.80))]
        def group(r):
            if r["id"].startswith("sea-capital-convoy"):return "convoy"
            if r["kind"] in ("restricted","pilgrimage"):return "restricted"
            if r["kind"] in ("ferry","platform_ferry","crew_passage"):return "ferry"
            if r["kind"] in ("coastal_trade",) or len(set(r["nations"]))==1:return "coastal"
            return "regional"
        for key,(col,lw,alpha) in categories:
            routes=[q for q in plan["shipping_routes"] if group(q)==key]
            for path in ("points","return_points"):
                seg=[s for q in routes for s in split(q[path])]
                if seg:ax.add_collection(LineCollection(seg,colors=col,linewidths=lw if path=="points" else lw*.66,alpha=alpha if path=="points" else alpha*.64,linestyles="solid" if path=="points" else "dashed",zorder=3 if key!="convoy" else 6))
        convoy=next((q for q in plan["shipping_routes"] if q["id"].startswith("sea-capital-convoy")),None)
        if convoy:
            for seg in split(convoy["points"]):
                for u,v in (seg[0],seg[-1]):
                    if abs(u)<1e-8 or abs(u-1)<1e-8:
                        ax.annotate("to east edge" if u==0 else "from west edge",(u,v),xytext=(6 if u==0 else -6,7),textcoords="offset points",ha="left" if u==0 else "right",color="#ffda92",weight="bold",fontsize=8,zorder=8)
    # Settlement symbols are always on stored settlement positions, not
    # offshore approach points. Nori retains its explicitly offshore towns.
    styles={"capital":("D",55,"#fff0af","Capital"),"city":("s",33,"#ffe2a4","City"),"town":("o",21,"#ffe1a3","Town"),
        "port":("^",28,"#99dce3","Port"),"village":("o",12,"#f9edce","Village"),"farmstead":("o",5,"#eecb87","Farmstead"),
        "outpost":("x",16,"#ffcc94","Outpost"),"landmark":("P",25,"#d7c3f2","Landmark"),
        "industrial_landmark":("P",28,"#ffb873","Industrial landmark"),"restricted_landmark":("P",22,"#e2b9d8","Restricted landmark"),
        "restricted_port":("^",25,"#e2b9d8","Restricted port")}
    used=[]
    for category,(mark,size,col,label) in styles.items():
        ss=[s for s in plan["settlements"] if s.get("size_class")==category and (zoom is None or zoom[0]<=s["uv"][0]<=zoom[2] and zoom[1]<=s["uv"][1]<=zoom[3])]
        if not ss:continue
        pts=np.array([s.get("planned_city_centre_uv",s["uv"]) if s["kind"]=="canal_city" else s["uv"] for s in ss])
        ax.scatter(pts[:,0],pts[:,1]*aspect,s=size*(1.12 if settlement_only else .76),marker=mark,c=col,edgecolors="#332e27" if mark not in ("x",) else None,linewidths=.45,zorder=7)
        used.append(Line2D([0],[0],marker=mark,ls="None",color=col,markeredgecolor="#332e27",markersize=6,label=label))
    featured={"platform_city","canal_city","pirate_seat","hidden_capital","foreign_port","obsidian_mine","pilgrimage_complex","platform_hub"}
    for s in plan["settlements"]:
        if s["kind"] not in featured:continue
        u,v=s.get("planned_city_centre_uv",s["uv"]) if s["kind"]=="canal_city" else s["uv"]
        if zoom is not None and not(zoom[0]<=u<=zoom[2] and zoom[1]<=v<=zoom[3]):continue
        name={"canal_city":"Khordall canal capital","pirate_seat":"Pirate Seat (J'Harras)","hidden_capital":"Hidden Capital","foreign_port":"Foreign Port","platform_hub":"Nori platform hub","pilgrimage_complex":"Watcher's Hallow"}.get(s["kind"],s["name"])
        ax.annotate(name,(u,v*aspect),xytext=(5,6),textcoords="offset points",fontsize=9 if settlement_only else 8,color="#fff3e0",zorder=9,bbox=dict(facecolor="#25282b",alpha=.73,edgecolor="none",pad=1.8))
    if settlement_only and zoom is None:
        for nat in nations:
            nid=int(nat["id"])
            if nid in (1,2,7,8,9,10,12):continue
            ys,xs=np.where(nn==nid)
            if len(xs):ax.annotate(nat["name"].split(" (")[0],(float(np.median(xs))/pw,float(np.median(ys))/ph*aspect),xytext=(0,-13),textcoords="offset points",ha="center",color="#eef0df",fontsize=8,weight="bold",zorder=8)
    if not settlement_only:
        cp=np.asarray(plan["canal_survey"]["excavation_points"]);ax.plot(cp[:,0],cp[:,1]*aspect,c="#ff83d1",lw=3,zorder=8)
    ax.axis("off");ax.set_aspect("equal")
    if zoom is None:ax.set_xlim(0,1);ax.set_ylim(aspect,0)
    else:ax.set_xlim(zoom[0],zoom[2]);ax.set_ylim(zoom[3]*aspect,zoom[1]*aspect)
    if settlement_only:
        title="Pagurath — settlements and land roads" if zoom is None else zoom[4]+" — settlements and roads"
        handles=used+[Line2D([0],[0],c="#e5c99a",label="Land road / track")]
        filename="preview_settlements_world_v8.png" if zoom is None else "preview_settlements_"+zoom[4].lower().replace("'","").replace(" ","_")+"_v8.png"
    else:
        title="Pagurath — expanded freight network, settlements and protected convoys"
        handles=[Line2D([0],[0],c="#ffcd80",lw=3,label="Canal convoy"),
            Line2D([0],[0],c="#90e1e4",lw=2,label="Regional trade"),
            Line2D([0],[0],c="#74c2c6",lw=1.5,label="Coastal cargo"),
            Line2D([0],[0],c="#75a9b2",label="Local ferry / crew passage"),
            Line2D([0],[0],c="#90e1e4",ls="--",label="Return voyage"),
            Line2D([0],[0],c="#e5c99a",label="Land road / track"),
            Line2D([0],[0],marker="D",ls="None",c="#fff0af",label="Capital"),
            Line2D([0],[0],marker="o",ls="None",c="#f9edce",label="Settlement"),
            Line2D([0],[0],c="#f2a49a",ls="--",label="No-travel zone")]
        filename="preview_transport_world_v8.png"
    ax.set_title(title,color="white",fontsize=18,pad=12)
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.022),ncol=3 if not settlement_only else 4,fontsize=9)
    fig.savefig(filename,dpi=175,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def run(loader=None):
    old=read("world_transport_plan_v7.json");civil=read("world_civilisation_plan_v8.json")
    if not old.get("canal_capital_plan") or not old.get("canal_convoy_audit",{}).get("outer_navigation_policy"):
        raise ValueError("Run and accept stage 25 wraparound before stage 26.")
    if not Path(RULE).exists():write(RULE,DEFAULTS)
    settings={**DEFAULTS,**read(RULE)}
    base={**P.DEFAULTS,**read(P.RULES_FILE)}
    cfg=read(G.RULE_FILE);cfg["refinements"]={**G.REFINEMENTS,**read(G.REFINEMENT_FILE)}
    base["plume_block_threshold"]=cfg["plume_block_threshold"]
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=(loader or G.load_terrain)(civil.get("planning_width",2560))
    assert abs(width-old["world_width_mi"])<.001 and abs(height-old["world_height_mi"])<.001
    print("Planning irregular streets and coastal quarters; retaining exact boatyards and bridges...",flush=True)
    city,state=organic_city(old,z,nation,hydro,settings)
    print(json.dumps(city["organic_growth_audit"],indent=2),flush=True)
    render_city(city,state,settings)
    P.render_boatyard_detail(city,state,base,path="preview_khordall_boatyard_frontage_v2.png")
    del state
    print("Adding screened coastal and international shipping services...",flush=True)
    env=G.WeatherEnsemble(width,height,cfg,meta)
    added,audit=expand_shipping(old,z,nation,hydro,fine_block,env,base,settings)
    print(json.dumps(audit,indent=2),flush=True)
    plan=dict(old,version=8,status="proposed_organic_capital_expanded_trade",canal_capital_plan=city,canal_capital_plan_ref="world_canal_capital_v2.json",shipping_routes=old["shipping_routes"]+added,expanded_trade_audit=audit)
    civil=dict(civil,version=9,canal_capital_plan_ref="world_canal_capital_v2.json")
    for p in (plan,civil):
        for s in p["settlements"]:
            if s["id"]==city["capital_id"]:
                s["capital_plan_id"]="khordall-organic-capital-v2"
                s["planned_core_radius_mi"]=city["original_circular_core_radius_mi"]
                s["planned_urban_radius_mi"]=city["planned_urban_extent_mi"]
    write("world_canal_capital_v2.json",city)
    write("world_transport_plan_v8.json",plan)
    write("world_civilisation_plan_v9.json",civil)
    write("world_expanded_trade_summary_v1.json",audit)
    render_world(plan,z,nation,nations,env,base)
    render_world(plan,z,nation,nations,env,base,True)
    for nid,label in ((8,"Khordall"),(9,"J'Harras"),(11,"Tharras")):
        yy,xx=np.where(nation==nid)
        if len(xx):render_world(plan,z,nation,nations,env,base,True,(max(0,xx.min()/nation.shape[1]-.025),max(0,yy.min()/nation.shape[0]-.025),min(1,xx.max()/nation.shape[1]+.025),min(1,yy.max()/nation.shape[0]+.025),label))
    print("Done. Stage 25, original terrain and Foundry files remain unchanged.",flush=True)

if __name__=="__main__":run()
