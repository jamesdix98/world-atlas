"""Pagurath stage 27: freshwater audit and maritime route classes.

Run beside stage 26 and the accepted v8 transport / v9 civilisation plans.
No changes to terrain, hydrology, city geometry, settlements or previous files.
Distances are planning-grid estimates, not surveys of drinking-water quality.
"""
import importlib.util, json, math, csv, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import label, binary_dilation, gaussian_filter
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from PIL import Image

spec=importlib.util.spec_from_file_location("stage26","26_expand_trade_and_capital.py")
if not Path("26_expand_trade_and_capital.py").exists():
    raise FileNotFoundError("Keep this script beside stage 26 and the accepted inputs.")
S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
P,G=S.P,S.G
read,write=P.read,P.write
RULE="world_navigation_water_rules_v1.json"
DEFAULTS=dict(
    near_water_mi=.5, water_review_mi=1.5,
    northern_reach_name="Hollow Reach",
    # The northern rim of the Void is a proposed navigational hazard, not a
    # new physical land or smoke exclusion. Editable in raster UV.
    northern_reach_u=[.43,.58], northern_reach_v=[.125,.325],
    northern_crossing_u=.5,
    southern_seam_v=[.64,.94],
    southern_camp_min_v=.80,
    salt_deadlands_clearance_mi=1.5,
    hazard_lore="Deep-water predators, unpredictable currents and intermittent smoke from the Void and northern circles; sparse refuges and no ordinary convoy guarantee.",
    hazard_service="Rare survey, naval, emergency or specialist charter only; no scheduled freight or passenger service.",
    potable_water_note="Rivers and lakes are mapped water, not guaranteed potable or perennial. Salt water is excluded. Wells, springs, cisterns and rain capture remain candidates, not verified sources."
)

def freshwater(plan,z,nation,hydro,width,height,settings):
    h,w=z.shape;dx,dy=width/w,height/h
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation<255)&(hydro!=2)
    # Four-connected islands. Rivers on dry land and dry banks of mapped
    # lakes are candidate access cells. This never counts the sea.
    cid,_=label(land)
    # Union longitude seam where dry land really continues over the edge.
    parent={}
    def root(x):
        while x in parent:x=parent[x]
        return x
    for a,b in zip(cid[:,0],cid[:,-1]):
        if a and b and a!=b:
            a,b=root(int(a)),root(int(b))
            if a!=b:parent[b]=a
    if parent:
        ids=np.arange(cid.max()+1)
        for x in parent:ids[x]=root(x)
        cid=ids[cid]
    # A mapped river intersecting a lake boundary is handled as lake access;
    # water bodies or rivers in sea pixels are not counted as drinking water.
    bank=land & binary_dilation(hydro==2,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool))
    bank[:,0]|=land[:,0]&(hydro[:,-1]==2)
    bank[:,-1]|=land[:,-1]&(hydro[:,0]==2)
    candidate=land & ((hydro==1)|bank)
    yy,xx=np.where(candidate)
    groups=defaultdict(list)
    for y,x,c in zip(yy,xx,cid[yy,xx]):groups[int(c)].append((int(y),int(x)))
    trees={}
    def tree(c):
        if c not in trees:
            points=np.asarray(groups[c],dtype=float)
            xy=(points[:,::-1]+.5)*[dx,dy]
            tiled=np.concatenate([xy,xy-[width,0],xy+[width,0]])
            trees[c]=(cKDTree(tiled),points.astype(int))
        return trees[c]
    records=[]
    for site in plan["settlements"]:
        u,v=site["uv"];x=int(u*w)%w;y=min(h-1,max(0,int(v*h)))
        c=int(cid[y,x]);kind=site["kind"]
        result=dict(site_id=site["id"],name=site["name"],nation_id=site["nation_id"],kind=kind,
            size_class=site.get("size_class"),uv=[u,v],same_island_distance_mi=None,source_access_uv=None,source_type=None)
        if kind=="canal_city":
            result.update(status="canal_city_supply_review",recommendation="Audit both banks separately: freshwater mains/cisterns, independent of saltwater canal; retain surveyed city.")
        elif site.get("offshore") or kind in ("platform_hub","platform_community","platform_city"):
            result.update(status="offshore_supply_review",recommendation="Rain collection, imported fresh water or other established platform supply; verify storage and resupply.")
        elif c==0:
            result.update(status="check_land_position",recommendation="Site cell is not verified dry land on this grid; inspect native terrain, do not move automatically.")
        elif c not in groups:
            result.update(status="no_mapped_source_on_island" if len(groups) else "hydrology_unavailable_or_empty",
                recommendation="Verify local springs, wells or rain-fed cisterns; no mapped river/lake access confirmed on this landmass.")
        else:
            t,pts=tree(c);d,i=t.query([u*width,v*height]);sy,sx=pts[int(i)%len(pts)]
            status="near_mapped_water" if d<=settings["near_water_mi"] else ("water_access_review" if d<=settings["water_review_mi"] else "remote_from_mapped_water")
            result.update(status=status,same_island_distance_mi=round(float(d),3),
                source_access_uv=[(int(sx)+.5)/w,(int(sy)+.5)/h],
                source_type="river_cell" if hydro[sy,sx]==1 else "lake_bank",
                recommendation="Check potability, seasonal flow and walkable access." if status=="near_mapped_water" else "Survey water transport, springs, wells or cisterns; distance is straight-line, not a walking route.")
        records.append(result)
    by=defaultdict(Counter)
    for r in records:by[r["nation_id"]][r["status"]]+=1
    return dict(version=1,source="hydro_mask.tif codes 1=river, 2=lake, distinct from ocean",river_land_cells=int(np.sum(land&(hydro==1))),lake_bank_cells=int(np.sum(bank)),water_source_cells=int(candidate.sum()),
        distance_method="Straight-line world miles to candidate river cell or dry lake bank on same four-connected island (periodic longitude); not water quality, road distance, groundwater or capacity.",
        thresholds_mi=[settings["near_water_mi"],settings["water_review_mi"]],potability_note=settings["potable_water_note"],
        totals=dict(Counter(r["status"] for r in records)),by_nation={str(k):dict(v) for k,v in by.items()},sites=records)

def route_crosses_reach(points,settings):
    if len(points)<2:return False
    p=np.asarray(points,float);a,b=p[:-1],p[1:];u=settings["northern_crossing_u"];lo,hi=settings["northern_reach_v"]
    cross=(np.minimum(a[:,0],b[:,0])<=u)&(np.maximum(a[:,0],b[:,0])>=u)&(np.abs(b[:,0]-a[:,0])<.5)&(a[:,0]!=b[:,0])
    if not cross.any():return False
    q=a[cross];r=b[cross];v=q[:,1]+(r[:,1]-q[:,1])*(u-q[:,0])/(r[:,0]-q[:,0])
    return bool(((v>=lo)&(v<=hi)).any())

def navigation(old,z,nation,hydro,fine_block,env,base,settings):
    sea,valid,weather,smoke,extra,excl,depthrisk,offrisk,dead=P.route_graph(old,z,nation,hydro,fine_block,env,base)
    scale=np.array([sea.width,sea.height]);gates={g["id"]:g for g in old["gateways"]}
    west,east=sorted(old["canal_survey"]["gateway_ids"],key=lambda k:gates[k]["approach_uv"][0])
    poly=copy.deepcopy(old["canal_survey"]["points"])
    if poly[0][0]>poly[-1][0]:poly.reverse()
    assert np.allclose(poly[0],gates[west]["approach_uv"],atol=2e-6) and np.allclose(poly[-1],gates[east]["approach_uv"],atol=2e-6)
    poly[0]=gates[west]["approach_uv"];poly[-1]=gates[east]["approach_uv"]
    def graph(mask):
        coo=sea.graph.tocoo();ok=mask[sea.y,sea.x]
        good=ok[coo.row]&ok[coo.col]&mask[sea.y[coo.row],sea.x[coo.col]]&mask[sea.y[coo.col],sea.x[coo.row]]
        return coo_matrix((coo.data[good],(coo.row[good],coo.col[good])),shape=coo.shape).tocsr()
    def node(gid,mask):
        u,v=gates[gid]["approach_uv"];x=int(u*sea.w)%sea.w;y=min(sea.h-1,int(v*sea.h))
        return int(sea.id[y,x]) if mask[y,x] else -1
    def leg(a,b,mask,gr,tree=None):
        na,nb=node(a,mask),node(b,mask)
        if min(na,nb)<0:return None
        ds,pr=tree if tree is not None else dijkstra(gr,directed=True,indices=na,return_predecessors=True)
        if not np.isfinite(ds[nb]):return None
        path=sea.unwind(na,nb,pr)
        pts=G.smooth_shipping(path,sea,mask,None,.16)
        raw=[sea.uv(k) for k in path]
        for p in (pts,raw):p[0]=gates[a]["approach_uv"];p[-1]=gates[b]["approach_uv"]
        yy,xx=G.sample_route_cells(pts,sea)
        if not mask[yy,xx].all():return None
        return pts,raw,float(ds[nb])
    def seams(p):
        a=np.asarray(p);diff=np.diff(a[:,0]);return [1 if d<0 else -1 for d in diff if abs(d)>.5]
    def record(rid,a,b,out,back,kind,cargo,stops,traffic,status,note,uses_canal=False):
        pts,raw,eff=out;ret,rr,be=back
        def sample(p):
            y,x=G.sample_route_cells(p,sea)
            # Canal cells are the only intentional dry crossing and have
            # already been surveyed in accepted stage 25.
            return y,x
        sy,sx=sample(pts);ry,rx=sample(ret)
        audit={}
        for name,field in weather.items():
            qa,qb=float(field[sy,sx].max()),float(field[ry,rx].max());th=env.rules["plume_block_threshold"]
            audit[name]=dict(outward_peak=round(qa,3),return_peak=round(qb,3),outward_weather_hold=qa>=th,return_weather_hold=qb>=th,outward_smoke_caution=qa>=.30,return_smoke_caution=qb>=.30)
        return dict(id=rid,from_id=a,to_id=b,nations=[gates[a]["nation_id"],gates[b]["nation_id"]],kind=kind,cargo=cargo,
            points=pts,return_points=ret,raw_grid_points=raw,raw_return_grid_points=rr,length_mi=round(P.path_len(pts,scale),3),return_length_mi=round(P.path_len(ret,scale),3),
            raw_grid_length_mi=round(P.path_len(raw,scale),3),raw_return_grid_length_mi=round(P.path_len(rr,scale),3),
            outward_weighted_miles=round(eff,3),return_weighted_miles=round(be,3),uses_proposed_canal=uses_canal,return_uses_proposed_canal=uses_canal,
            pirate_customs_required=False,pirate_customs_gateway_id=None,customs_stop_uv=None,customs_stop_site_id=None,
            ordered_gateway_ids=stops,return_gateway_ids=stops[::-1],via_gateway_ids=stops[1:-1],
            weather_scenarios=audit,weather_hold_in=[k for k,v in audit.items() if v["outward_weather_hold"] or v["return_weather_hold"]],
            weather_caution_in=[k for k,v in audit.items() if v["outward_smoke_caution"] or v["return_smoke_caution"]],
            outward_max_smoke_exposure=round(float(smoke[sy,sx].max()),3),return_max_smoke_exposure=round(float(smoke[ry,rx].max()),3),
            status=status,traffic_class=traffic,scheduled_service=traffic!="exceptional_charter",note=note)
    # Respect every old route geometry: only the service class changes for
    # existing links that cross the exposed northern corridor. No removal
    # of the accepted canal convoys, which continue to be the regular route.
    routes=copy.deepcopy(old["shipping_routes"]);hazard_ids=[]
    def mark(r):
        r.setdefault("previous_kind",r["kind"]);r.setdefault("previous_status",r.get("status"))
        r.update(kind="hazardous_passage",traffic_class="exceptional_charter",scheduled_service=False,
            status="proposed_rare_hazardous_passage",hazard_zone=settings["northern_reach_name"],
            hazard_lore=settings["hazard_lore"],service_restriction=settings["hazard_service"])
        hazard_ids.append(r["id"])
    for r in routes:
        if r["id"].startswith("sea-capital-convoy"):continue
        if set(r["nations"])=={7,11} or any(route_crosses_reach(r[k],settings) for k in ("points","return_points")):mark(r)
    # If previous regional routes only visually formed a direct passage,
    # add an explicit rare Brythos–Tharras route around the northern Void.
    direct=[r for r in routes if r["id"] in hazard_ids and set(r["nations"])=={7,11}]
    if not direct:
        north=valid.copy();north[:,[0,-1]]=False
        col=int(settings["northern_crossing_u"]*sea.w);v0,v1=settings["northern_reach_v"]
        v=(np.arange(sea.h)+.5)/sea.h
        north[(v<v0)|(v>v1),max(0,col-1):min(sea.w,col+2)]=False
        gr=graph(north)
        # Start near the obsidian island and arrive at a northern Tharras
        # harbour; test candidates rather than inventing offshore settlements.
        starts=sorted([k for k,g in gates.items() if g["nation_id"]==7 and g["site_kind"] in ("obsidian_mine","naval_port") and node(k,north)>=0],key=lambda k:(gates[k]["site_kind"]!="obsidian_mine",gates[k]["approach_uv"][1]))
        ends=sorted([k for k,g in gates.items() if g["nation_id"]==11 and g["site_kind"] in ("wind_trade_port","fishing_village") and node(k,north)>=0],key=lambda k:gates[k]["approach_uv"][1])
        chosen=None
        for a in starts:
            na=node(a,north);tree=dijkstra(gr,directed=True,indices=na,return_predecessors=True)
            for b in ends[:12]:
                out=leg(a,b,north,gr,tree)
                if out is None or not route_crosses_reach(out[0],settings):continue
                back=leg(b,a,north,gr)
                if back is not None and route_crosses_reach(back[0],settings):chosen=(a,b,out,back);break
            if chosen:break
        del gr,north
        if chosen:
            a,b,out,back=chosen
            r=record("sea-hollow-reach-01",a,b,out,back,"hazardous_passage",[],[a,b],"exceptional_charter","proposed_rare_hazardous_passage",settings["hazard_service"])
            mark(r);routes.append(r)
        else:
            print("WARNING: no navigable northern direct passage could be surveyed; no line invented.",flush=True)
    # The requested return goes EAST across the right edge, then comes in
    # from the left to western Khordall and through the canal into its East
    # harbour. Force exactly one eastward wrap; no central-ocean shortcut.
    wrap=valid.copy();wrap &= dead>=settings["salt_deadlands_clearance_mi"]
    col=int(.5*sea.w);wrap[:,max(0,col-1):min(sea.w,col+2)]=False
    v=(np.arange(sea.h)+.5)/sea.h;vlo,vhi=settings["southern_seam_v"]
    wrap[(v<vlo)|(v>vhi),0]=False;wrap[(v<vlo)|(v>vhi),-1]=False
    # A nearest coastal gateway need not have Deadlands clearance if it is
    # not near Deadlands, but no offshore route can cross land or the Void.
    assert node(west,wrap)>=0,"Accepted west canal mouth is blocked."
    gr=graph(wrap)
    tree=dijkstra(gr,directed=True,indices=node(west,wrap),return_predecessors=True)
    south=sorted([k for k,g in gates.items() if g["nation_id"]==1 and g["site_kind"] in ("salt_export_port","salt_mine_camp") and g["approach_uv"][0]>.5 and g["approach_uv"][1]>=settings["southern_camp_min_v"]],key=lambda k:gates[k]["approach_uv"][0],reverse=True)
    salt=None
    for camp in south:
        out=leg(west,camp,wrap,gr,tree)
        if out is None or seams(out[0])!=[-1]:continue
        back=leg(camp,west,wrap,gr)
        if back is None or seams(back[0])!=[1]:continue
        # Join exact surveyed canal in both directions. Cost of the canal
        # estimated as its length (not an engineered lock/towing time).
        cl=P.path_len(poly,scale)
        out=(P.join(poly[::-1],out[0]),P.join(poly[::-1],out[1]),out[2]+cl)
        back=(P.join(back[0],poly),P.join(back[1],poly),back[2]+cl)
        salt=record("sea-southern-salt-wrap-01",east,camp,out,back,"salt_wraparound_service",["salt","provisions"],[east,west,camp],"regular_freight","proposed_scheduled_salt_service","Eastbound return from southeast Salt Plains across east map edge into west Khordall, then through the surveyed canal to East harbour.",True)
        salt["return_wrap_direction"]="eastbound_right_edge_to_left_edge"
        salt["return_wrap_crossings"]=1;salt["outward_wrap_crossings"]=1
        salt["return_route_name"]="Southern Salt Plains — eastern Khordall return"
        routes.append(salt);break
    del gr,wrap
    if salt is None:
        print("WARNING: no screened wraparound route from a southeast Salt Plains gateway to the west canal mouth. No route was invented. Inspect seam window and coastal approaches.",flush=True)
    # Existing route geometries, and especially the convoys, remain identical.
    for a,b in zip(old["shipping_routes"],routes):
        assert a["points"]==b["points"] and a["return_points"]==b["return_points"]
        if a["id"].startswith("sea-capital-convoy"):assert a==b
    check=dict(version=1,hazard_zone=dict(name=settings["northern_reach_name"],bounds_uv=[settings["northern_reach_u"],settings["northern_reach_v"]],lore=settings["hazard_lore"],status="proposed_campaign_lore_not_measured_monster_territory",service=settings["hazard_service"]),
        hazardous_route_ids=hazard_ids,regular_brythos_tharras_route_ids=[r["id"] for r in routes if set(r["nations"])=={7,11} and r["id"] not in hazard_ids],
        salt_return=dict(id=salt["id"],departure=gates[salt["to_id"]]["site_name"],arrival="Khordall canal capital — East harbour",return_length_mi=salt["return_length_mi"],eastward_wrap_crossings=1,via_canal=True) if salt else None,
        settlement_geometry_preserved=True,canal_convoy_geometry_preserved=True,notes=["Rare passages are not ordinary freight links, even when their drawn geometry was retained.","Existing salt services and local ferries remain unless their route crosses the designated hazardous reach.","Hazard and ship service rules are proposals, not confirmed monster biology or shipping schedules."])
    assert all(r["id"].startswith("sea-capital-convoy") for r in routes if set(r["nations"])=={7,11} and r["id"] not in hazard_ids)
    return routes,check

def render_world(plan,z,nation,nations,env,settings,nav):
    settlement_only=False;zoom=None;FT=5280.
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
            ("regional",("#90e1e4",1.6,.87)),("convoy",("#ffcd80",2.9,.98)),("restricted",("#bdacd7",1.1,.80)),("salt_wrap",("#c9c2ff",2.2,.95)),("hazard",("#ea956e",1.35,.80))]
        def group(r):
            if r["kind"]=="hazardous_passage":return "hazard"
            if r["kind"]=="salt_wraparound_service":return "salt_wrap"
            if r["id"].startswith("sea-capital-convoy"):return "convoy"
            if r["kind"] in ("restricted","pilgrimage"):return "restricted"
            if r["kind"] in ("ferry","platform_ferry","crew_passage"):return "ferry"
            if r["kind"] in ("coastal_trade",) or len(set(r["nations"]))==1:return "coastal"
            return "regional"
        for key,(col,lw,alpha) in categories:
            routes=[q for q in plan["shipping_routes"] if group(q)==key]
            for path in ("points","return_points"):
                seg=[s for q in routes for s in split(q[path])]
                if seg:ax.add_collection(LineCollection(seg,colors=col,linewidths=lw if path=="points" else lw*.66,alpha=alpha if path=="points" else alpha*.64,linestyles="dotted" if key=="hazard" else ("solid" if path=="points" else "dashed"),zorder=6 if key in ("convoy","hazard","salt_wrap") else 3))
        # The rare route remains visible but distinct from scheduled cargo.
        hz=nav["hazard_zone"];u,v=hz["bounds_uv"]
        ax.text((u[0]+u[1])/2,(v[0]+v[1])/2*aspect-.045,hz["name"]+" • rare passage",ha="center",color="#ffb493",fontsize=8,zorder=8,bbox=dict(facecolor="#25282b",edgecolor="none",alpha=.8,pad=2))
        sr=next((r for r in plan["shipping_routes"] if r["kind"]=="salt_wraparound_service"),None)
        if sr:
            for seg in split(sr["return_points"]):
                for x,y in (seg[0],seg[-1]):
                    if abs(x)<1e-8 or abs(x-1)<1e-8:
                        ax.annotate("Salt return → east harbour" if x==0 else "Salt return → west edge",(x,y),xytext=(6 if x==0 else -6,-12),textcoords="offset points",ha="left" if x==0 else "right",color="#d8ceff",fontsize=8,weight="bold",zorder=9)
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
        title="Pagurath — scheduled shipping, rare passages and Salt Plains return"
        handles=[Line2D([0],[0],c="#ffcd80",lw=3,label="Canal convoy"),
            Line2D([0],[0],c="#90e1e4",lw=2,label="Regional trade"),
            Line2D([0],[0],c="#74c2c6",lw=1.5,label="Coastal cargo"),
            Line2D([0],[0],c="#75a9b2",label="Local ferry / crew passage"),
            Line2D([0],[0],c="#90e1e4",ls="--",label="Return voyage"),
            Line2D([0],[0],c="#ea956e",ls=":",lw=2,label="Rare hazardous passage"),
            Line2D([0],[0],c="#c9c2ff",ls="--",lw=2,label="Salt Plains wraparound"),
            Line2D([0],[0],c="#e5c99a",label="Land road / track"),
            Line2D([0],[0],marker="D",ls="None",c="#fff0af",label="Capital"),
            Line2D([0],[0],marker="o",ls="None",c="#f9edce",label="Settlement"),
            Line2D([0],[0],c="#f2a49a",ls="--",label="No-travel zone")]
        filename="preview_transport_world_v9.png"
    ax.set_title(title,color="white",fontsize=18,pad=12)
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.022),ncol=3 if not settlement_only else 4,fontsize=9)
    fig.savefig(filename,dpi=175,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def render_water(plan,audit,z,nation,hydro,nations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    aspect=plan["world_height_mi"]/plan["world_width_mi"]
    w=min(z.shape[1],2000);h=round(w*aspect)
    zz=G.resize(z,w,h,Image.Resampling.BILINEAR);nn=G.resize(nation,w,h,Image.Resampling.NEAREST)
    pal=np.tile(to_rgb("#ad9b88"),(256,1))
    for n in nations:pal[int(n["id"])]=to_rgb(n["colour"])
    land=zz>0;rgb=np.where(land[:,:,None],pal[nn]*.45+.09,np.array([.07,.15,.19]))
    fig,ax=plt.subplots(figsize=(17,12),facecolor="#20282b")
    ax.imshow(rgb,extent=[0,1,aspect,0])
    hy=G.resize((hydro>0).astype(np.uint8)*255,w,h,Image.Resampling.BOX)>0
    overlay=np.zeros((h,w,4));overlay[:,:,:3]=[.16,.84,.92];overlay[:,:,3]=hy*.85
    ax.imshow(overlay,extent=[0,1,aspect,0])
    styles={
      "near_mapped_water":("#83e1ab","o","Near mapped river/lake"),
      "water_access_review":("#f5d18a","o","Water access review"),
      "remote_from_mapped_water":("#f39c73","o","Remote from mapped water"),
      "no_mapped_source_on_island":("#f0808a","o","No mapped same-island source"),
      "hydrology_unavailable_or_empty":("#c4a2aa","o","No hydrology coverage confirmed"),
      "check_land_position":("#ffebd3","x","Check land position"),
      "offshore_supply_review":("#a6bdf9","s","Platform supply review"),
      "canal_city_supply_review":("#fff2b7","D","Canal city: both banks supply review")}
    handles=[]
    for status,(color,marker,title) in styles.items():
        records=[s for s in audit["sites"] if s["status"]==status]
        if not records:continue
        p=np.asarray([s["uv"] for s in records]);ax.scatter(p[:,0],p[:,1]*aspect,c=color,marker=marker,s=12 if marker=="o" else 30,
            edgecolors="#20282b" if marker!="x" else None,linewidths=.4,zorder=4)
        handles.append(Line2D([0],[0],marker=marker,ls="none",color=color,label=f"{title} ({len(records)})",markersize=6))
    if hy.any():handles.append(Line2D([0],[0],c="#29d6eb",label="Mapped hydrology",lw=2))
    ax.set_xlim(0,1);ax.set_ylim(aspect,0);ax.set_aspect("equal");ax.axis("off")
    ax.set_title("Pagurath — mapped freshwater access (not potability)",color="white",fontsize=18,pad=12)
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.022),ncol=3,fontsize=9)
    fig.text(.5,.028,"No settlement locations changed • same-island straight-line distance • wells, springs and water quality require survey",ha="center",color="#ccc",fontsize=9)
    fig.savefig("preview_freshwater_audit_v1.png",dpi=175,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)

def run(loader=None):
    old=read("world_transport_plan_v8.json");civil=read("world_civilisation_plan_v9.json")
    if old["version"]!=8 or civil["version"]!=9 or not old.get("canal_convoy_audit"):
        raise ValueError("Run the accepted stage 26 outputs first.")
    if not Path(RULE).exists():write(RULE,DEFAULTS)
    settings={**DEFAULTS,**read(RULE)}
    base={**P.DEFAULTS,**read(P.RULES_FILE)}
    cfg=read(G.RULE_FILE);cfg["refinements"]={**G.REFINEMENTS,**read(G.REFINEMENT_FILE)}
    base["plume_block_threshold"]=cfg["plume_block_threshold"]
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=(loader or G.load_terrain)(civil.get("planning_width",2560))
    assert abs(width-old["world_width_mi"])<.001 and abs(height-old["world_height_mi"])<.001
    print("Auditing settlement access to freshwater on the same landmass...",flush=True)
    audit=freshwater(old,z,nation,hydro,width,height,settings)
    print(json.dumps(audit["totals"],indent=2),flush=True)
    print("Classifying the northern passage and routing the southern Salt Plains return...",flush=True)
    env=G.WeatherEnsemble(width,height,cfg,meta)
    routes,nav=navigation(old,z,nation,hydro,fine_block,env,base,settings)
    print(json.dumps(nav,indent=2),flush=True)
    plan=dict(old,version=9,status="proposed_navigation_classes_and_water_audit",shipping_routes=routes,navigation_audit=nav,freshwater_audit_ref="world_freshwater_audit_v1.json")
    civilnew=dict(civil,version=10,freshwater_audit_ref="world_freshwater_audit_v1.json")
    assert plan["settlements"]==old["settlements"] and civilnew["settlements"]==civil["settlements"]
    render_world(plan,z,nation,nations,env,base,nav)
    render_water(plan,audit,z,nation,hydro,nations)
    write("world_transport_plan_v9.json",plan);write("world_civilisation_plan_v10.json",civilnew)
    write("world_navigation_audit_v1.json",nav);write("world_freshwater_audit_v1.json",audit)
    with open("world_freshwater_audit_v1.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(audit["sites"][0]));writer.writeheader();writer.writerows(audit["sites"])
    print("Done. Previous plans, settlements, terrain and city unchanged.",flush=True)
if __name__=="__main__":run()
