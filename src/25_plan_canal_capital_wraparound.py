"""Pagurath stage 25: circular canal capital and protected international freight.
Requires accepted stage 24 outputs and 24_refine_coasts_and_trade.py.
Does not modify terrain or the accepted plans.
"""
import json, math, argparse, importlib.util
from pathlib import Path
from functools import lru_cache
from scipy.sparse import coo_matrix
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from PIL import Image

def load_stage24():
    spec=importlib.util.spec_from_file_location("stage24", "24_refine_coasts_and_trade.py")
    if not spec or not Path("24_refine_coasts_and_trade.py").exists():
        raise FileNotFoundError("Keep this script beside stage 24.")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
G=load_stage24()
read,write=G.read,G.write
RULES_FILE="world_canal_capital_rules_v4.json"
DEFAULTS={
    "city_radius_to_dry_length":0.56,
    "canal_width_ft":100.,
    "quay_setback_ft":25.,
    "bridge_fractions":[0.22,0.50,0.78],
    "bridge_abutment_setback_ft":26.,
    "civil_street_gradewise_review_pct":8.,
    "terrace_slope_review_pct":12.,
    "capital_status":"planned_geometry_not_terrain_edit",
    # Marine travel exclusion in the channel south of the Four Forests.
    # Raster UV coordinates, editable after the actual world preview.
    "no_travel_zone_uv":[0.18,0.49],
    "no_travel_zone_radii_uv":[0.102,0.041],
    "outer_route_dividing_meridian_u":0.50,
    "deadlands_gate_latitude_fraction":0.55,
    "outer_seam_min_offset_v":0.015,
    "outer_seam_max_offset_v":0.040,
    "deadlands_gate_band_mi":5.0,
    "deadlands_northern_gate_latitude_fraction":0.22,
    "western_port_max_u":0.15,
    "tharras_east_port_preference_fraction":0.25,
    "deadlands_standoff_mi":1.5,
    "waterfront_building_rows":10,
    "inland_precinct_rows":24,
    "building_lot_width_ft":34.,
    "building_depth_ft":48.,
    "waterfront_street_gap_ft":19.,
    "boatyard_frontage_ft":76.,
    "boatyard_depth_ft":153.,
    "boatyard_spacing_ft":12.,
    "boatyard_basin_width_ft":34.,
    "boatyard_basin_length_ft":96.,
    "boatyard_building_depth_ft":38.,
    "promenade_width_ft":14.,
    "promenade_bank_setback_ft":4.,
    "boatyard_bridge_bearing_ft":4.,
    "deep_water_start_ft":450.,
    "deep_water_full_risk_ft":1800.,
    "open_water_start_mi":2.,
    "open_water_full_risk_mi":10.,
    "depth_risk_weight":4.,
    "offshore_risk_weight":1.8,
    "convoy_headwind_cost_cap":2.8,
    "western_port_min_offset_mi":1.,
    "require_canal_for_brythos_tharras":True,
    "require_canal_for_khordall_tharras":True
}
SCALE_FT=5280.

def path_len(p,scale):return G.path_length(p,*scale)
def join(*paths):
    out=[]
    for p in paths:
        for q in p:
            q=list(map(float,q))
            if not out or np.linalg.norm(np.asarray(q)-out[-1])>1e-8:out.append(q)
    return out

def geometry_samples(z,nation,hydro,uvbox,scale):
    """Use the original DEM in a local window, plus accepted national mask.
    Only fallback for synthetic tests with no DEM; production stage24 needs TIFF."""
    u0,v0,u1,v1=uvbox
    if Path("elevation_5ft.tif").exists():
        import rasterio
        from rasterio.windows import Window
        with rasterio.open("elevation_5ft.tif") as src:
            h,w=src.height,src.width
            x0=max(0,int(u0*w)-2);x1=min(w,int(math.ceil(u1*w))+2)
            y0=max(0,int(v0*h)-2);y1=min(h,int(math.ceil(v1*h))+2)
            zz=src.read(1,window=Window(x0,y0,x1-x0,y1-y0),masked=True).astype(np.float32).filled(np.nan)
        mask=np.load("world_nation_mask.npy",allow_pickle=False) if Path("world_nation_mask.npy").exists() else nation
        native=True
    else:
        h,w=z.shape;x0=y0=0;zz=z;mask=nation;native=False
    native_step=min(scale[0]/w,scale[1]/h)*SCALE_FT
    def sample(uv):
        uv=np.asarray(uv,float);u,v=uv[...,0],uv[...,1]
        a=np.clip(v*h-.5-y0,0,zz.shape[0]-1);b=np.clip(u*w-.5-x0,0,zz.shape[1]-1)
        elev=map_coordinates(zz,[a,b],order=1,mode="nearest")
        pol=mask[np.clip((v*mask.shape[0]).astype(int),0,mask.shape[0]-1),np.clip((u*mask.shape[1]).astype(int),0,mask.shape[1]-1)]
        river=hydro[np.clip((v*hydro.shape[0]).astype(int),0,hydro.shape[0]-1),np.clip((u*hydro.shape[1]).astype(int),0,hydro.shape[1]-1)]
        dry=(elev>1)&np.isfinite(elev)&(pol==8)&(river!=2)
        return elev,dry
    return sample,native,native_step

def plan_city(old,z,nation,hydro,settings):
    scale=np.asarray([old["world_width_mi"],old["world_height_mi"]],float)
    survey=old["canal_survey"]
    cut=np.asarray(survey["excavation_points"],float)*scale
    if cut.shape!=(2,2):raise ValueError("Stage 24 must have a straight verified dry cut.")
    cut=cut[np.argsort(cut[:,0])]
    W,E=cut;length=float(np.linalg.norm(E-W))
    if length<=0:raise ValueError("Canal dry cut length is zero.")
    centre=(W+E)/2;axis=(E-W)/length;south=np.array([-axis[1],axis[0]])
    if south[1]<0:south=-south
    radius=length*float(settings["city_radius_to_dry_length"])
    if radius<length/2:raise ValueError("City radius must span the full canal cut.")
    half=settings["canal_width_ft"]/(2*SCALE_FT)
    if half>=radius/3:raise ValueError("Canal too wide relative to city radius.")
    margin=radius*1.35
    uvbox=np.r_[(centre-margin*2)/scale,(centre+margin*2)/scale]
    sample,native,native_step=geometry_samples(z,nation,hydro,uvbox,scale)
    def uv(x,y):
        x,y=np.broadcast_arrays(x,y)
        return (centre+x[...,None]*axis+y[...,None]*south)/scale
    def evaluate(x,y):
        return sample(uv(x,y))
    # Map in canal-aligned physical miles. Clip both half-city envelopes to dry land;
    # no platform city or invented reclamation. Distinct planning grid from raster.
    n=max(201,min(801,math.ceil(2*margin*SCALE_FT/max(5.,native_step/2))))
    t=np.linspace(-margin,margin,n);x,y=np.meshgrid(t,t)
    U=uv(x,y);elev,dry=sample(U)
    circle=x*x+y*y<=radius*radius
    dredge=(np.abs(x)<=length/2)&(np.abs(y)<=half)
    north=circle&dry&~dredge&(y<-half)
    south_mask=circle&dry&~dredge&(y>half)
    step=(t[1]-t[0]); gy,gx=np.gradient(elev,step*SCALE_FT,step*SCALE_FT)
    grade=100*np.hypot(gx,gy)
    # Use a land-only neighbourhood to avoid claiming coastline faces have
    # measured internal grading. Native resolution is reported explicitly.
    land_area=float(step*step)
    def stats(mask):
        if not np.any(mask):return dict(dry_area_mi2=0,needs_terracing_fraction=None,bank_anchor_uv=None)
        score=(x+.03*length)**2+(np.abs(y)-.35*radius)**2
        score=score+np.minimum(np.nan_to_num(grade,nan=1000),100)*(.003*radius*radius)
        i=np.argmin(np.where(mask,score,np.inf))
        return dict(dry_area_mi2=round(float(mask.sum()*land_area),4),
            needs_terracing_fraction=round(float(np.mean(grade[mask]>settings["terrace_slope_review_pct"])),3),
            bank_anchor_uv=U.reshape(-1,2)[i].tolist(),
            elevation_range_ft=[round(float(np.nanmin(elev[mask])),1),round(float(np.nanmax(elev[mask])),1)])
    districts=[dict(id="north_bank",name="North bank",side="north",**stats(north)),
               dict(id="south_bank",name="South bank",side="south",**stats(south_mask))]
    if any(not d["dry_area_mi2"] for d in districts):raise ValueError("Both banks must have usable dry land; inspect canal survey.")
    # Save explicit clipped raster footprints as per-row runs, with exact transform
    # (canal-aligned local grid) for future Foundry generation, not a water polygon.
    def runs(mask):
        rows=[]
        for iy,row in enumerate(mask):
            d=np.diff(np.r_[False,row,False].astype(np.int8))
            a=np.flatnonzero(d==1);b=np.flatnonzero(d==-1)
            if len(a):rows.append([iy,[[int(i),int(j)] for i,j in zip(a,b)]])
        return rows
    for d,m in zip(districts,(north,south_mask)):d["footprint_row_runs_half_open"]=runs(m)
    # Candidate ring/radial streets and quays, only where on dry city land.
    # They are planning reservations; steep parts flagged, not falsely graded.
    streets=[]
    def street(label,kind,xy):
        xy=np.asarray(xy,float);q=uv(xy[:,0],xy[:,1]);zz,ok=sample(q)
        ok &= (np.sum(xy**2,axis=1)<=radius**2*1.0001)&(np.abs(xy[:,1])>half)
        delta=np.diff(np.r_[False,ok,False].astype(np.int8))
        for aa,bb in zip(np.flatnonzero(delta==1),np.flatnonzero(delta==-1)):
            if bb-aa<2:continue
            p=q[aa:bb];zs=zz[aa:bb];dist=np.linalg.norm(np.diff(p*scale,axis=0),axis=1)*SCALE_FT
            grades=np.abs(np.diff(zs))/np.maximum(dist,.01)*100
            streets.append(dict(id=f"capital-street-{len(streets)+1:03d}",name=label,kind=kind,points=p.tolist(),
                bank="north" if np.mean(xy[aa:bb,1])<0 else "south",
                max_sampled_along_grade_pct=round(float(np.max(grades)),2),
                needs_grading_review=bool(np.max(grades)>settings["civil_street_gradewise_review_pct"]),
                status="reserved_alignment_requires_local_grade_design"))
    for side,sgn in (("North",-1),("South",1)):
        for fraction in (.58,.89):
            r=radius*fraction
            angle=np.linspace(.035,math.pi-.035,350)
            street(side+" ring street","ring_street",np.c_[r*np.cos(angle),sgn*r*np.sin(angle)])
        for frac in (-.62,0,.62):
            X=radius*frac;lim=math.sqrt(radius**2-X**2)*.95
            street(side+" radial approach","radial_street",np.c_[np.full(180,X),sgn*np.linspace(half+settings["quay_setback_ft"]/SCALE_FT,lim,180)])
        street(side+" canal quay","quay",np.c_[np.linspace(-length*.49,length*.49,500),np.full(500,sgn*(half+settings["quay_setback_ft"]/SCALE_FT))])
    bridges=[];issues=[]
    for idx,f in enumerate(settings["bridge_fractions"],1):
        # Choose closest valid abutments to intended spacing. Bridge spans only
        # the proposed cut; survey checks both banks independently.
        xx=(float(f)-.5)*length;abb=half+settings["bridge_abutment_setback_ft"]/SCALE_FT
        options=np.linspace(xx-.045*length,xx+.045*length,41)
        found=None
        for X in sorted(options,key=lambda X:abs(X-xx)):
            if abs(X)>=length*.48:continue
            sides=np.linspace(half+3/SCALE_FT,abb,8)
            nn=np.c_[np.full(8,X),-sides];ss=np.c_[np.full(8,X),sides]
            zn,kn=sample(uv(nn[:,0],nn[:,1]));zs,ks=sample(uv(ss[:,0],ss[:,1]))
            if np.all(kn)&np.all(ks) and X*X+abb*abb<radius*radius:
                found=(X,float(zn[-1]),float(zs[-1]));break
        if found is None:
            issues.append(dict(reason="bridge_abutments_unresolved",fraction=f));continue
        X,zn,zs=found;pts=uv([X,X],[-abb,abb]).tolist()
        bridges.append(dict(id=f"capital-bridge-{idx}",name=["West bridge","Central bridge","East bridge"][min(idx-1,2)],
            kind="canal_bridge",points=pts,centre_uv=uv(X,0).tolist(),fraction=round(X/length+.5,4),
            span_ft=round(2*abb*SCALE_FT,1),north_abutment_elevation_ft=round(zn,1),south_abutment_elevation_ft=round(zs,1),
            deck_type="high_clearance_or_opening_bridge_to_keep_shipping_navigable",
            status="proposed_bridge_needs_grade_and_ship_clearance_survey"))
    # Detailed canal-front survey in physical feet. Full footprints are checked
    # against the accepted national mask, native DEM, canal and circular city.
    # The dimensions scale down only for extremely short cuts/test fixtures.
    f=min(1.,max(.22,length*SCALE_FT/3500.));ft=f/SCALE_FT
    lot=settings["building_lot_width_ft"]*ft
    depth=settings["building_depth_ft"]*ft
    gap=settings["waterfront_street_gap_ft"]*ft
    yard_w=settings["boatyard_frontage_ft"]*ft
    yard_d=settings["boatyard_depth_ft"]*ft
    pitch=yard_w+settings["boatyard_spacing_ft"]*ft
    basin_w=settings["boatyard_basin_width_ft"]*ft
    basin_d=settings["boatyard_basin_length_ft"]*ft
    building_d=settings["boatyard_building_depth_ft"]*ft
    promenade_w=settings["promenade_width_ft"]*ft
    promenade_setback=settings["promenade_bank_setback_ft"]*ft
    promenade_offset=promenade_setback+promenade_w/2
    bearing=settings["boatyard_bridge_bearing_ft"]*ft
    if not (yard_w>basin_w+2*bearing+4*ft and basin_d>promenade_setback+promenade_w+3*ft
            and yard_d>basin_d+building_d+8*ft and pitch>yard_w and promenade_w>0):
        raise ValueError("Boatyard dimensions must leave room for bridge bearings, basin, and rear building.")
    bridge_x=[(b["fraction"]-.5)*length for b in bridges]
    reserved_x=[-.62*radius,0.,.62*radius,*bridge_x]
    road_half=12*ft
    rings=[.58*radius,.89*radius]
    def rectangle(x0,x1,y0,y1):
        return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]],float)
    def sample_rect(x0,x1,y0,y1):
        nx=max(3,min(100,int(math.ceil((x1-x0)*SCALE_FT/5))+1))
        ny=max(3,min(100,int(math.ceil((y1-y0)*SCALE_FT/5))+1))
        a,b=np.meshgrid(np.linspace(x0,x1,nx),np.linspace(y0,y1,ny))
        q=uv(a,b);zz,ok=sample(q)
        good=np.all(ok)&np.all(a*a+b*b<=radius*radius)&np.all(np.abs(b)>half)
        return bool(good),zz
    def circle_road_clear(x0,x1,y0,y1):
        # Closest and farthest radii of the requested rectangle; don't overlap
        # either planned ring road or the bridge/radial road reservations.
        closest=math.hypot(0 if x0<=0<=x1 else min(abs(x0),abs(x1)),0 if y0<=0<=y1 else min(abs(y0),abs(y1)))
        far=math.hypot(max(abs(x0),abs(x1)),max(abs(y0),abs(y1)))
        return not any(closest-road_half<r<far+road_half for r in rings) and not any(x0-road_half<k<x1+road_half for k in reserved_x)
    parcels=[];buildings=[];yard_bounds={"north":[],"south":[]}
    promenade_bridges=[];promenades=[];openings={"north":[],"south":[]}
    for bank,sgn in (("north",-1),("south",1)):
        # A long series of private lots on each bank. One narrow inlet, one
        # building and private yard, with a continuous public promenade in front.
        # All lots are terrain checked before reserving them.
        count=int(math.floor((.96*length-yard_w)/pitch))+1
        targets=(np.arange(count)-(count-1)/2)*pitch
        for i,target in enumerate(targets,1):
            selected=None
            offsets=np.array([0,-.12,.12,-.24,.24])*pitch
            for cx in target+offsets:
                x0,x1=cx-yard_w/2,cx+yard_w/2
                if x0<-.49*length or x1>.49*length:continue
                y0,y1=sorted((sgn*(half+max(.5*ft,promenade_setback*.4)),sgn*(half+yard_d)))
                if any(x0<q[1]+2*ft and x1>q[0]-2*ft for q in yard_bounds[bank]):continue
                good,zz=sample_rect(x0,x1,y0,y1)
                if not good or not circle_road_clear(x0,x1,y0,y1):continue
                # Both bridge bearings sit on the dry side of the planned inlet.
                # The centre opening is intended to be excavated, never a
                # permanent low bridge or obstruction of the canal.
                ox0,ox1=cx-basin_w/2,cx+basin_w/2
                pw0,pw1=sorted((sgn*(half+promenade_setback),sgn*(half+promenade_setback+promenade_w)))
                left,_=sample_rect(ox0-bearing,ox0-.1*ft,pw0,pw1)
                right,_=sample_rect(ox1+.1*ft,ox1+bearing,pw0,pw1)
                if not (left and right):continue
                selected=(cx,x0,x1,y0,y1,zz,ox0,ox1,pw0,pw1);break
            if selected is None:continue
            cx,x0,x1,y0,y1,zz,ox0,ox1,pw0,pw1=selected
            yard_bounds[bank].append((x0,x1,y0,y1))
            outer=rectangle(x0,x1,y0,y1)
            # Single private inlet extends back from the canal, open to a
            # small working courtyard. No basin is counted as existing water.
            yw0,yw1=sorted((sgn*half,sgn*(half+basin_d)))
            basin=rectangle(ox0,ox1,yw0,yw1)
            by0,by1=sorted((sgn*(half+yard_d-building_d-3*ft),sgn*(half+yard_d-3*ft)))
            building=rectangle(x0+5*ft,x1-5*ft,by0,by1)
            gid=f"canal-boatyard-{bank}-{i:03d}"
            bid=f"capital-promenade-bridge-{bank}-{i:03d}"
            blid=f"canal-building-{len(buildings)+1:05d}"
            deck=rectangle(ox0-bearing,ox1+bearing,pw0,pw1)
            bridge_y=sgn*(half+promenade_offset)
            bridge_points=uv([ox0-bearing,ox1+bearing],[bridge_y,bridge_y]).tolist()
            promenade_bridges.append(dict(id=bid,boatyard_id=gid,bank=bank,kind="opening_pedestrian_bridge",
                points=bridge_points,deck_polygon_uv=uv(deck[:,0],deck[:,1]).tolist(),
                clear_opening_width_ft=round(basin_w*SCALE_FT,2),deck_width_ft=round(promenade_w*SCALE_FT,2),
                span_ft=round((basin_w+2*bearing)*SCALE_FT,2),
                operation="movable bascule or swing span opens to leave private basin entrance clear; pedestrians wait while vessels pass",
                status="proposed_opening_bridge_requires_navigation_clearance_and_grade_design"))
            openings[bank].append((ox0-bearing,ox1+bearing,bid,bridge_points))
            buildings.append(dict(id=blid,bank=bank,use="shipyard_workshop",associated_boatyard_id=gid,
                polygon_uv=uv(building[:,0],building[:,1]).tolist(),row=0,needs_terracing_review=True,
                status="concept_private_boatyard_building"))
            parcels.append(dict(id=gid,bank=bank,kind="private_boatyard",ownership="individual_property_concept",
                footprint_uv=uv(outer[:,0],outer[:,1]).tolist(),proposed_basin_uv=uv(basin[:,0],basin[:,1]).tolist(),
                launch_mouth_uv=uv([ox0,ox1],[sgn*half,sgn*half]).tolist(),
                building_id=blid,promenade_bridge_id=bid,
                private_access_path_uv=uv([x0+8*ft,x0+8*ft,x0+12*ft],[bridge_y,sgn*(half+yard_d-building_d-8*ft),sgn*(half+yard_d-building_d-3*ft)]).tolist(),
                frontage_ft=round(yard_w*SCALE_FT,2),depth_ft=round(yard_d*SCALE_FT,2),
                basin_width_ft=round(basin_w*SCALE_FT,2),basin_length_ft=round(basin_d*SCALE_FT,2),
                elevation_range_ft=[round(float(np.min(zz)),1),round(float(np.max(zz)),1)],
                status="proposed_individual_wet_berth_and_workshop_needs_excavation_and_clearance_survey"))
        if not openings[bank]:
            issues.append(dict(reason="no_private_boatyards_passed_terrain_survey",bank=bank))
    # One public walkway on each side of the canal, with explicit opening
    # bridges across the private entrances. Survey each dry segment; retain
    # unsurveyed gaps explicitly rather than pretending they are walkable.
    streets[:]=[q for q in streets if q["kind"]!="quay"]
    row_counts={}
    for bank,sgn in (("north",-1),("south",1)):
        walkway_y=sgn*(half+promenade_offset)
        a=-.49*length
        segments=[]
        def dry_prom(a,b):
            if b-a<1e-10:return
            xs=np.linspace(a,b,max(3,int(math.ceil((b-a)*SCALE_FT/3))+1))
            ys=np.array([walkway_y-promenade_w/2,walkway_y,walkway_y+promenade_w/2])
            px,py=np.meshgrid(xs,ys)
            zq,ok=sample(uv(px,py))
            ok=np.all(ok&(px*px+py*py<=radius*radius)&(np.abs(py)>half),axis=0)
            # Include the full intended alignment in the plan. For each span,
            # flags accurately distinguish surveyed dry pavement from a gap.
            i=0
            while i<len(xs)-1:
                state=bool(ok[i]&ok[i+1]);j=i+1
                while j<len(xs)-1 and bool(ok[j]&ok[j+1])==state:j+=1
                points=uv([xs[i],xs[j]],[walkway_y,walkway_y]).tolist()
                segments.append(dict(kind="promenade" if state else "promenade_gap_requires_survey",
                    points=points,width_ft=round(promenade_w*SCALE_FT,2),
                    status="proposed_dry_walkway" if state else "needs_retaining_wall_or_local_boardwalk_design"))
                if state:street(bank.title()+" public promenade","waterfront_promenade",np.c_[xs[i:j+1],np.full(j-i+1,walkway_y)])
                i=j
        for x0,x1,bid,points in sorted(openings[bank]):
            dry_prom(a,x0)
            segments.append(dict(kind="opening_bridge",bridge_id=bid,points=points,status="proposed_movable_span",width_ft=round(promenade_w*SCALE_FT,2)))
            a=x1
        dry_prom(a,.49*length)
        gaps=sum(q["kind"]=="promenade_gap_requires_survey" for q in segments)
        promenades.append(dict(id=f"canal-promenade-{bank}",bank=bank,segments=segments,
            width_ft=round(promenade_w*SCALE_FT,2),gap_count=gaps,
            status="continuous_proposed_alignment_with_gaps_requiring_design" if gaps else "continuous_proposed_alignment_with_opening_bridges"))
        if gaps:issues.append(dict(reason="promenade_local_terrain_gaps",bank=bank,gap_count=gaps))
        # Service lane immediately behind the private buildings, separated from
        # the public promenade and followed by the next dense urban rows.
        quay=half+yard_d+gap*.65
        street(bank.title()+" rear boatyard service lane","boatyard_service_lane",
            np.c_[np.linspace(-.49*length,.49*length,500),np.full(500,sgn*quay)])
        row_counts[bank]=[]
        cursor=quay+gap*.6
        for row in range(int(settings["waterfront_building_rows"])+int(settings["inland_precinct_rows"])):
            inner=row<int(settings["waterfront_building_rows"])
            lot_w=lot if inner else lot*1.65
            row_depth=depth if inner else depth*1.55
            row_gap=gap if inner else gap*1.45
            first=cursor;last=first+row_depth
            cursor=last+row_gap
            if last>.94*radius:break
            y0,y1=sorted((sgn*first,sgn*last))
            count=0
            # Parallel, regular terraces and warehouse rows. Slightly staggered
            # lots prevent every cross street from lining up.
            extent=.47*length if inner else .96*radius
            for cx in np.arange(-extent+(row%2)*lot_w*.35,extent,lot_w+3*ft):
                x0,x1=cx-lot_w/2,cx+lot_w/2
                if not circle_road_clear(x0,x1,y0,y1):continue
                if any(x0<q[1]+gap*.65 and x1>q[0]-gap*.65 and y0<q[3]+gap*.65 and y1>q[2]-gap*.65 for q in yard_bounds[bank]):continue
                good,zz=sample_rect(x0,x1,y0,y1)
                if not good:continue
                q=rectangle(x0,x1,y0,y1)
                variation=float(np.max(zz)-np.min(zz));needs=variation/SCALE_FT/max(min(lot_w,row_depth),1e-8)*100>settings["terrace_slope_review_pct"]
                use=("warehouse" if (row+int(cx/lot))%3==0 else "chandlery_market") if row<2 else ("workshop" if row<4 else "row_housing")
                buildings.append(dict(id=f"canal-building-{len(buildings)+1:05d}",bank=bank,use=use,row=row+1,
                    polygon_uv=uv(q[:,0],q[:,1]).tolist(),needs_terracing_review=bool(needs),status="concept_building_footprint"))
                count+=1
            row_counts[bank].append(count)
            # A clear carriageway between rows, broken where the dock/yard lies.
            street_y=sgn*(last+row_gap/2)
            sx=np.linspace(-extent,extent,400);sy=np.full_like(sx,street_y)
            row_ok=np.ones(len(sx),bool)
            for x0,x1,y0,y1 in yard_bounds[bank]:
                if y0-gap/2<=street_y<=y1+gap/2:row_ok&=~((sx>=x0-gap*.6)&(sx<=x1+gap*.6))
            changes=np.diff(np.r_[False,row_ok,False].astype(np.int8))
            for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
                if b-a>=2:street(bank.title()+f" row {row+1} street","waterfront_row_street" if inner else "inland_row_street",np.c_[sx[a:b],sy[a:b]])
        # Road reservations directly into the bridgeheads.
        for X in bridge_x:
            lim=min(radius*.49,math.sqrt(max(radius**2-X**2,0))*.95)
            street(bank.title()+" bridge approach","bridge_approach",np.c_[np.full(100,X),sgn*np.linspace(half+settings["bridge_abutment_setback_ft"]/SCALE_FT,lim,100)])
    for k,q in enumerate(streets,1):q["id"]=f"capital-street-{k:03d}"
    for b in buildings:b.setdefault("status","concept_building_footprint")
    angles=np.linspace(0,2*math.pi,361)
    capital=next(s for s in old["settlements"] if s["kind"]=="canal_city")
    out=dict(version=1,capital_id=capital["id"],name=capital["name"],coordinate_space="raster_uv",status=settings["capital_status"],
        centre_uv=(centre/scale).tolist(),original_land_anchor_uv=capital["uv"],world_scale_mi=scale.tolist(),
        radius_mi=round(radius,5),diameter_mi=round(radius*2,5),canal_width_ft=settings["canal_width_ft"],
        surveyed_dry_cut_mi=survey["estimated_dry_cut_mi"],canal_cut_uv=(cut/scale).tolist(),
        circular_envelope_uv=uv(radius*np.cos(angles),radius*np.sin(angles)).tolist(),
        footprint_grid=dict(local_x_mi_first=float(t[0]),local_y_mi_first=float(t[0]),sample_spacing_mi=float(step),
            shape=[n,n],axis_east=axis.tolist(),axis_south=south.tolist(),native_dem_sampled=native,native_dem_min_cell_ft=round(native_step,2)),
        districts=districts,street_reservations=streets,bridge_reservations=bridges,issues=issues,
        shipyard_reservations=parcels,promenade_reservations=promenades,promenade_bridge_reservations=promenade_bridges,
        building_footprints=buildings,waterfront_row_counts=row_counts,
        boatyard_summary=dict(north=sum(q["bank"]=="north" for q in parcels),south=sum(q["bank"]=="south" for q in parcels),
            individual_boatyards=len(parcels),opening_footbridges=len(promenade_bridges),proposed_dimensions_scale_factor=round(f,4)),
        waterfront_plan_note="Regular private boatyard lots with individual rear buildings and wet berths. A public promenade runs immediately alongside the canal, with opening footbridges over private basin mouths. All geometry conceptual, not terrain excavation.",
        proposed_landscape="Terraced city banks, continuous cut and quays; existing DEM untouched.",
        local_geometry_note="City centre is cartographic (in canal); original site remains dry travel anchor.")
    return out,(t,x,y,elev,dry,north,south_mask,grade,dredge,centre,axis,south,radius,half,scale)

def no_travel_mask(w,h,settings):
    u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
    cu,cv=settings["no_travel_zone_uv"];ru,rv=settings["no_travel_zone_radii_uv"]
    # Expand by half a cell so route verification is conservative at the edge.
    return ((u-cu)/(ru+.5/w))**2+((v-cv)/(rv+.5/h))**2<=1

def route_graph(old,z,nation,hydro,fine_block,env,settings):
    width,height=old["world_width_mi"],old["world_height_mi"]
    h,w=z.shape;sw=min(G.SEA_WIDTH,w);sh=max(1,round(h*sw/w))
    land=G.resize((fine_block|(z>0)|(nation>0)|(hydro==2)|~np.isfinite(z)).astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
    if Path("world_nation_mask.npy").exists():
        orig=np.load("world_nation_mask.npy",allow_pickle=False)
        land|=G.resize((orig>0).astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
    depth=G.resize(z.astype(np.float32),sw,sh,Image.Resampling.BILINEAR)
    core,smoke=env.fields(sw,sh);weather=env.sea_risks(sw,sh)
    closed=np.zeros(land.shape,bool)
    # Respect the accepted customs closure, including its longer protected-trade
    # restriction. Only the selected new international services use this graph.
    for b in old["exclusions"]:
        if b["kind"]=="closed_southern_strait_lane":
            u=int(b["u"]*sw);y=int(b["v0"]*sh);end=min(sh,max(y+1,int(math.ceil(b["v1"]*sh))))
            closed[y:end,max(0,u-1):min(sw,u+2)]=True
    if not np.any(closed):raise ValueError("No accepted Circle 1 shipping closure found in v6.")
    exclusion=no_travel_mask(sw,sh,settings)
    valid=~land&~core&~env.void_mask(sw,sh)&(smoke<env.rules["plume_block_threshold"])&~closed&~exclusion&np.isfinite(depth)
    # Longitude wraps for the outer convoy; local modes are restricted later.
    coast=G.periodic_distance(land,width/sw,height/sh)
    depthrisk=np.clip((-depth-settings["deep_water_start_ft"])/(settings["deep_water_full_risk_ft"]-settings["deep_water_start_ft"]),0,1)
    offrisk=np.clip((coast-settings["open_water_start_mi"])/(settings["open_water_full_risk_mi"]-settings["open_water_start_mi"]),0,1)
    extra=settings["depth_risk_weight"]*depthrisk+settings["offshore_risk_weight"]*offrisk
    cost=1+.35*np.exp(-coast/.45)+.25*np.exp(-np.maximum(-depth,0)/60)+9*smoke+extra
    sea=G.Grid(valid,cost,width,height,wind=env.wind_fields(sw,sh),wind_ref=env.wind_ref)
    # Model scheduled departures and assisted towing/engine escorts: a strong
    # headwind still costs more, within the designated corridor.
    cap=settings["convoy_headwind_cost_cap"]
    if cap is not None:
        rows=np.repeat(np.arange(len(sea.cells),dtype=np.int32),np.diff(sea.graph.indptr))
        cols=sea.graph.indices
        dx=np.abs(sea.x[rows]-sea.x[cols]);dx=np.minimum(dx,sea.w-dx)*sea.dx
        dy=(sea.y[rows]-sea.y[cols])*sea.dy
        base=np.hypot(dx,dy)*(cost[sea.y[rows],sea.x[rows]]+cost[sea.y[cols],sea.x[cols]])*.5
        sea.graph.data=np.minimum(sea.graph.data,base*float(cap)).astype(np.float32)
    deadland=G.resize((nation==12).astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
    deadland_distance=G.periodic_distance(deadland,width/sw,height/sh)
    return sea,valid,weather,smoke,extra,exclusion,depthrisk,offrisk,deadland_distance

def build_freight(old,sea,valid,weather,smoke,extra,settings,deadland_distance):
    scale=np.asarray([sea.width,sea.height]);gates={g["id"]:g for g in old["gateways"]}
    canal=old["canal_survey"]; poly=canal["points"]
    west,east=[gates[i] for i in canal["gateway_ids"]]
    if west["approach_uv"][0]>east["approach_uv"][0]:west,east=east,west
    if poly[0][0]>poly[-1][0]:poly=poly[::-1]
    if not np.allclose(poly[0],west["approach_uv"],atol=2e-6) or not np.allclose(poly[-1],east["approach_uv"],atol=2e-6):
        raise ValueError("Accepted canal portal records disagree.")
    seat=next(g for g in gates.values() if g["site_kind"]=="pirate_seat" and g["nation_id"]==9)
    # Map gateway coordinates only onto the exact accepted sea-grid cell.
    # On changed terrain fail visibly instead of snapping boats onto land.
    def node(g):
        u,v=g["approach_uv"];i=int(u*sea.w)%sea.w;j=min(sea.h-1,int(v*sea.h))
        k=int(sea.id[j,i])
        if k<0:return None
        d=np.linalg.norm((np.asarray(sea.uv(k))-g["approach_uv"])*scale)
        if d>math.hypot(sea.dx,sea.dy)*.52:return None
        return k
    mandatory=[seat,west,east]
    if any(node(g) is None for g in mandatory):raise ValueError("Accepted seat or canal portal is not safe on rebuilt sea grid; keep stage24 resolution.")
    # Feeders and local revisions remain regional. Only the international
    # trunk is allowed to cross the map seam, using the periodic sea graph.
    b=next(b for b in old["exclusions"] if b["kind"]=="closed_southern_strait_lane")
    col=int(b["u"]*sea.w);y=int(b["v0"]*sea.h)
    regional=valid.copy();regional[:,[0,-1]]=False
    customs_valid=regional.copy();customs_valid[y:,max(0,col-1):min(sea.w,col+2)]=False
    trunk_valid=valid.copy()
    trunk_valid &= deadland_distance>=settings["deadlands_standoff_mi"]
    # Routing controls apply only to this service, not world geography:
    # disallow crossing the central meridian, even south of the Void.
    cu=float(settings["outer_route_dividing_meridian_u"]);c=int(cu*sea.w)
    trunk_valid[:,max(0,c-1):min(sea.w,c+2)]=False
    # Locate the eastern Deadlands coast directly from its raster mask.
    # The seam exit window is south of the east-coast navigation gate;
    # crossing the gate northbound is only possible east of the Deadlands.
    dy,dx=np.where(deadland_distance<1e-7)
    if not len(dy):raise ValueError("Deadlands coastline missing from the sea planning grid.")
    north,south=float(dy.min()/sea.h),float((dy.max()+1)/sea.h)
    gate_v=north+(south-north)*float(settings["deadlands_gate_latitude_fraction"])
    north_gate_v=north+(south-north)*float(settings["deadlands_northern_gate_latitude_fraction"])
    if not north<north_gate_v<gate_v<south:raise ValueError("Invalid Deadlands navigation gate latitudes.")
    xx=(np.arange(sea.w)+.5)/sea.w
    gates_east=[]
    for gv in (gate_v,north_gate_v):
        gr=int(gv*sea.h);local=np.abs(dy-gr)<=max(2,int(.025*sea.h))
        if not np.any(local):raise ValueError("No Deadlands coast near the selected navigation gate.")
        coast_u=float((dx[local].max()+1)/sea.w)
        min_u=coast_u+float(settings["deadlands_standoff_mi"])/sea.width
        max_u=min(.985,min_u+float(settings["deadlands_gate_band_mi"])/sea.width)
        if min_u>=max_u:raise ValueError("No space for offshore Deadlands east-coast corridor.")
        trunk_valid[gr,(xx>=cu)&((xx<min_u)|(xx>max_u))]=False
        if not np.any(trunk_valid[gr]&(xx>=min_u)&(xx<=max_u)):
            raise ValueError("East Deadlands navigation gate blocked by land, smoke or clearance.")
        gates_east.append((gr,min_u,max_u))
    # Permit a seam crossing only in the latitude band leading toward the
    # east Deadlands coast, not around its northern side or polar waters.
    min_v=gate_v+float(settings["outer_seam_min_offset_v"])
    max_v=min(.94,south+float(settings["outer_seam_max_offset_v"]))
    if min_v>=max_v:raise ValueError("Invalid outer-convoy seam crossing window.")
    yy=(np.arange(sea.h)+.5)/sea.h
    trunk_valid[(yy<min_v)|(yy>max_v),0]=False
    trunk_valid[(yy<min_v)|(yy>max_v),-1]=False
    outer_policy=dict(dividing_meridian_u=cu,seam_latitude_window_v=[min_v,max_v],
        east_deadlands_gates=[dict(v=float((r+.5)/sea.h),u_range=[lo,hi]) for r,lo,hi in gates_east],
        status="routing_constraints_only_not_physical_exclusions")
    masks={"base":regional,"customs":customs_valid,"outer":trunk_valid}
    def filtered(mask):
        coo=sea.graph.tocoo();ok=mask[sea.y,sea.x]
        # Removing cells from an otherwise valid graph can make diagonal
        # corners newly forbidden as well: check both orthogonal side cells.
        good=ok[coo.row]&ok[coo.col]&mask[sea.y[coo.row],sea.x[coo.col]]&mask[sea.y[coo.col],sea.x[coo.row]]
        return coo_matrix((coo.data[good],(coo.row[good],coo.col[good])),shape=coo.shape).tocsr()
    graphs={k:filtered(m) for k,m in masks.items()}
    reverse={k:g.T.tocsr() for k,g in graphs.items()}
    @lru_cache(maxsize=10)
    def tree(k,mode="base",rev=False):
        return dijkstra(reverse[mode] if rev else graphs[mode],directed=True,indices=k,return_predecessors=True)
    def cost(a,b,mode="base"):
        na,nb=node(a),node(b)
        if na is None or nb is None:return float("inf")
        if not masks[mode][sea.y[na],sea.x[na]] or not masks[mode][sea.y[nb],sea.x[nb]]:return float("inf")
        return float(tree(na,mode)[0][nb]+tree(na,mode,True)[0][nb])
    def connected(a,b,mode="base"):
        na,nb=node(a),node(b)
        if na is None or nb is None or sea.component[na]!=sea.component[nb]:return False
        if not masks[mode][sea.y[na],sea.x[na]] or not masks[mode][sea.y[nb],sea.x[nb]]:return False
        return np.isfinite(tree(na,mode)[0][nb])
    def choose(candidates,anchor,mode="base"):
        pairs=[(cost(anchor,g,mode),g) for g in candidates]
        pairs=[(q,g) for q,g in pairs if np.isfinite(q)]
        if not pairs:raise ValueError("No safe gateway matches required freight leg: "+anchor["site_name"])
        return min(pairs,key=lambda x:x[0])[1]
    port11=[g for g in gates.values() if g["nation_id"]==11 and g["site_kind"]=="wind_trade_port"]
    west_ports=[g for g in gates.values() if g["nation_id"]==8 and g["site_kind"]=="export_port" and
        (west["approach_uv"][0]-g["approach_uv"][0])*sea.width>=settings["western_port_min_offset_mi"]]
    preferred=[g for g in west_ports if g["approach_uv"][0]<=settings["western_port_max_u"]]
    # Real western-facing ports, not the northern forest harbour chain.
    western=choose(preferred or west_ports,west,"base")
    east_candidates=[g for g in gates.values() if g["nation_id"]==11 and g["site_kind"] in
        ("wind_trade_port","fishing_village","harbour","port","coastal_town")]
    reachable_tharras=[g for g in east_candidates if connected(western,g,"outer")]
    if not reachable_tharras:raise ValueError("No eastern Tharras port reachable through the west seam and east Deadlands corridor.")
    us=[g["approach_uv"][0] for g in east_candidates]
    threshold=max(us)-(max(us)-min(us))*settings["tharras_east_port_preference_fraction"]
    eastern=[g for g in reachable_tharras if g["approach_uv"][0]>=threshold]
    if not eastern:
        raise ValueError("No safe eastern Tharras coastal gateway; review Deadlands buffer and weather.")
    trade=[g for g in eastern if g["site_kind"]=="wind_trade_port"]
    # Prefer a major port if one really is on the east side; otherwise reserve
    # a freight terminal upgrade at a verified existing eastern fishing harbour.
    tharras=max(trade or eastern,key=lambda g:g["approach_uv"][0])
    upgrade=tharras["site_kind"]!="wind_trade_port"
    brythos=choose([g for g in gates.values() if g["nation_id"]==7 and g["site_kind"] in ("naval_port","platform_city")],seat,"customs")
    khordall=east
    def stop_name(g):
        if g["id"]==east["id"]:return "Khordall canal capital — East harbour"
        if g["id"]==west["id"]:return "Khordall canal capital — West harbour"
        return g["site_name"]
    legs={}
    def leg(a,b,mode="base"):
        key=(a["id"],b["id"],mode)
        if key in legs:return legs[key]
        i,j=node(a),node(b)
        if i is None or j is None:raise ValueError("Gateway affected by new exclusion: "+a["site_name"]+" / "+b["site_name"])
        dist,pred=tree(i,mode)
        if not np.isfinite(dist[j]) or not masks[mode][sea.y[i],sea.x[i]] or not masks[mode][sea.y[j],sea.x[j]]:raise ValueError("No safe route "+a["site_name"]+" -> "+b["site_name"])
        path=sea.unwind(i,j,pred);raw=[sea.uv(k) for k in path]
        pts=G.smooth_shipping(path,sea,masks[mode],None,.16)
        # Preserve exact gate coordinate from accepted plan; centre coordinates
        # differ by at most float rounding (all in the same valid cell).
        pts[0]=a["approach_uv"];pts[-1]=b["approach_uv"]
        yy,xx=G.sample_route_cells(pts,sea)
        if not np.all(masks[mode][yy,xx]):
            # Retain the unsmoothed navigation track rather than corner-cut
            # a hard exclusion or buffer.
            pts=[list(q) for q in raw];pts[0]=a["approach_uv"];pts[-1]=b["approach_uv"]
            yy,xx=G.sample_route_cells(pts,sea)
            if not np.all(masks[mode][yy,xx]):raise ValueError("Raw route crossed land or exclusion.")
        if mode=="outer":
            # Longitude is continuous through the wrap: westbound departure
            # has a 0 -> 1 jump; the return has a 1 -> 0 jump.
            d=np.diff(np.asarray(pts)[:,0]);jumps=d[np.abs(d)>.5]
            westbound=a["nation_id"]==8
            if len(jumps)!=1 or (jumps[0]>0)!=westbound:
                raise ValueError("Outer convoy did not make exactly one seam crossing in the required direction.")
            for gr,lo,hi in gates_east:
                if not np.any((yy==gr)&((xx+.5)/sea.w>=lo)&((xx+.5)/sea.w<=hi)):
                    raise ValueError("Outer convoy failed eastern Deadlands gate check.")
        result=(pts,raw,float(dist[j]))
        legs[key]=result
        return result
    def direction(stops,default_mode="base",convoy=False):
        pieces=[];raw=[];effort=0.;outside=[]
        for a,b in zip(stops,stops[1:]):
            if {a["id"],b["id"]}=={west["id"],east["id"]}:
                p=poly if a["id"]==west["id"] else poly[::-1]
                pieces.append(p);raw.append(p);effort+=canal["cost_weighted_miles"]
            else:
                mode=default_mode
                if convoy:
                    ids={a["id"],b["id"]}
                    if ids=={western["id"],tharras["id"]}:mode="outer"
                    elif seat["id"] in ids:mode="customs"
                p,q,e=leg(a,b,mode);pieces.append(p);raw.append(q);effort+=e;outside.append(p)
        return join(*pieces),join(*raw),effort,outside
    def metrics(parts):
        ys=[];xs=[]
        for p in parts:
            y,x=G.sample_route_cells(p,sea);ys.extend(y);xs.extend(x)
        # Distance-weighted exposure: each sample is a small coarse-grid step,
        # use independent physical segment midpoints for a defensible average.
        risk_dist=0.;distance=0.
        for group in parts:
            p=np.asarray(group,float)
            for a,b in zip(p,p[1:]):
                delta=b-a
                if abs(delta[0])>.5:delta[0]-=np.sign(delta[0])
                L=float(np.linalg.norm(delta*scale))
                if L<=0:continue
                count=max(1,int(math.ceil(L/min(sea.dx,sea.dy)*3)))
                q=a+(np.arange(count)+.5)[:,None]/count*delta
                iy=np.clip((q[:,1]*sea.h).astype(int),0,sea.h-1);ix=(np.floor(q[:,0]*sea.w).astype(int))%sea.w
                risk_dist+=float(np.mean(extra[iy,ix]))*L;distance+=L
        return dict(open_ocean_mi=round(distance,2),fictional_hazard_weighted_mi=round(risk_dist,2),
            mean_hazard_score=round(risk_dist/max(distance,1e-9),3))
    def service(id,start,cargo,kind="canal_freight"):
        customs=start["nation_id"]==7
        stops=([start,seat,east] if customs else [east])+[west,western,tharras]
        pts,raw,eff,outer=direction(stops,convoy=True);ret,rr,back,outer_r=direction(stops[::-1],convoy=True)
        sy,sx=G.sample_route_cells(pts,sea);by,bx=G.sample_route_cells(ret,sea)
        weather_audit={}
        for name,field in weather.items():
            a=float(np.max(field[sy,sx]));b=float(np.max(field[by,bx]))
            th=settings.get("plume_block_threshold",.72)
            weather_audit[name]=dict(outward_peak=round(a,3),return_peak=round(b,3),
                outward_weather_hold=a>=th,return_weather_hold=b>=th,outward_smoke_caution=a>=.30,return_smoke_caution=b>=.30)
        if connected(start,tharras):
            direct,_,de=leg(start,tharras);direct_r,_,dr=leg(tharras,start)
            comparison=dict(**metrics([direct,direct_r]),
                round_trip_length_mi=round(path_len(direct,scale)+path_len(direct_r,scale),2),
                round_trip_weighted_mi=round(de+dr,2),status="comparison_only_not_scheduled")
        else:
            comparison=dict(status="no_direct_path_on_current_screened_graph")
        ordered_ids=[g["id"] for g in stops]
        # Exact portal and customs anchors are present in both polylines;
        # the natural graph does not contain the artificial cut edge.
        for P,seq in ((pts,stops),(ret,stops[::-1])):
            arr=np.asarray(P);k=0
            for g in seq:
                hits=np.flatnonzero(np.linalg.norm(arr[k:]-g["approach_uv"],axis=1)<1e-6)
                if not len(hits):raise ValueError("A required freight stop disappeared.")
                k+=int(hits[0])+1
        return dict(id=id,from_id=start["id"],to_id=tharras["id"],nations=[start["nation_id"],11],kind=kind,cargo=cargo,
            status="proposed_scheduled_canal_convoy",service="protected_western_wraparound_canal_convoy",
            points=pts,return_points=ret,raw_grid_points=raw,raw_return_grid_points=rr,
            length_mi=round(path_len(pts,scale),3),return_length_mi=round(path_len(ret,scale),3),
            raw_grid_length_mi=round(path_len(raw,scale),3),raw_return_grid_length_mi=round(path_len(rr,scale),3),
            outward_weighted_miles=round(eff,3),return_weighted_miles=round(back,3),
            uses_proposed_canal=True,return_uses_proposed_canal=True,via_canal_required=True,
            pirate_customs_required=customs,**(dict(pirate_customs_gateway_id=seat["id"],customs_stop_uv=seat["approach_uv"],customs_stop_site_id=seat["site_id"]) if customs else {}),
            via_gateway_ids=ordered_ids[1:-1],ordered_gateway_ids=ordered_ids,return_gateway_ids=ordered_ids[::-1],
            ordered_stop_names=[stop_name(g) for g in stops],
            outward_canal_direction="east_to_west",return_canal_direction="west_to_east",
            weather_scenarios=weather_audit,weather_hold_in=[k for k,v in weather_audit.items() if v["outward_weather_hold"] or v["return_weather_hold"]],
            weather_caution_in=[k for k,v in weather_audit.items() if v["outward_smoke_caution"] or v["return_smoke_caution"]],
            outward_max_smoke_exposure=round(float(np.max(smoke[sy,sx])),3),return_max_smoke_exposure=round(float(np.max(smoke[by,bx])),3),
            planned_route_risk=metrics(outer+outer_r),direct_non_canal_comparison=comparison,
            risk_comparison_note="Compare both total depth/coast hazard-weighted miles and mean exposure; the no-travel zone is excluded from all active routes.",
            note="Main outer convoy departs west Khordall, crosses the western map edge and re-enters from the east, skirts the eastern Deadlands offshore and continues north to eastern Tharras. No Deadlands trade call.")
    new=[];replace=[]
    for pair,start,required in (({7,11},brythos,settings["require_canal_for_brythos_tharras"]),({8,11},khordall,settings["require_canal_for_khordall_tharras"])):
        if not required:continue
        prior=[r for r in old["shipping_routes"] if set(r["nations"])==pair and r["kind"] not in ("ferry","restricted")]
        cargo=sorted({c for r in prior for c in r.get("cargo",[])}) or ["fish","food","manufactured_goods"]
        r=service("sea-capital-convoy-"+str(start["nation_id"]),start,cargo)
        new.append(r);replace.extend([q["id"] for q in prior])
    # Retain unaffected routes, but no existing marked lane may remain inside
    # the new hard exclusion. Preserve their exact port/customs/canal calls.
    rerouted=[];suspended=[];retained=[]
    blocked=no_travel_mask(sea.w,sea.h,settings)
    def hits_zone(points):
        if not points:return False
        y,x=G.sample_route_cells(points,sea)
        return bool(np.any(blocked[y,x]))
    def existing_stops(r,key):
        start_id,end_id=(r["from_id"],r["to_id"]) if key=="points" else (r["to_id"],r["from_id"])
        required={start_id,end_id}
        if r.get("pirate_customs_required"):required.add(r["pirate_customs_gateway_id"])
        if r.get("uses_proposed_canal" if key=="points" else "return_uses_proposed_canal"):required.update((west["id"],east["id"]))
        arr=np.asarray(r[key])
        def index(gid):
            q=np.asarray(gates[gid]["approach_uv"]);d=np.linalg.norm(arr-q,axis=1)
            return int(np.argmin(d))
        middle=sorted(required-{start_id,end_id},key=index)
        return [gates[k] for k in [start_id,*middle,end_id]]
    def recalc(r):
        mode="customs" if r.get("pirate_customs_required") else "base"
        p,raw,eff,_=direction(existing_stops(r,"points"),mode)
        q,rr,back,_=direction(existing_stops(r,"return_points"),mode)
        sy,sx=G.sample_route_cells(p,sea);by,bx=G.sample_route_cells(q,sea)
        audit={}
        for k,f in weather.items():
            a,b=float(np.max(f[sy,sx])),float(np.max(f[by,bx]));th=settings["plume_block_threshold"]
            audit[k]=dict(outward_peak=round(a,3),return_peak=round(b,3),outward_weather_hold=a>=th,return_weather_hold=b>=th,outward_smoke_caution=a>=.3,return_smoke_caution=b>=.3)
        return dict(r,points=p,return_points=q,raw_grid_points=raw,raw_return_grid_points=rr,
            length_mi=round(path_len(p,scale),3),return_length_mi=round(path_len(q,scale),3),
            raw_grid_length_mi=round(path_len(raw,scale),3),raw_return_grid_length_mi=round(path_len(rr,scale),3),
            outward_weighted_miles=round(eff,3),return_weighted_miles=round(back,3),
            outward_max_smoke_exposure=round(float(np.max(smoke[sy,sx])),3),return_max_smoke_exposure=round(float(np.max(smoke[by,bx])),3),
            weather_scenarios=audit,weather_hold_in=[k for k,v in audit.items() if v["outward_weather_hold"] or v["return_weather_hold"]],
            weather_caution_in=[k for k,v in audit.items() if v["outward_smoke_caution"] or v["return_smoke_caution"]],
            revised_for_northern_no_travel_zone=True)
    for r in old["shipping_routes"]:
        if r["id"] in replace:continue
        if hits_zone(r["points"]) or hits_zone(r["return_points"]):
            try:
                updated=recalc(r)
                if hits_zone(updated["points"]) or hits_zone(updated["return_points"]):raise ValueError("Route still enters exclusion")
                retained.append(updated);rerouted.append(r["id"])
            except (ValueError,KeyError) as e:
                suspended.append(dict(id=r["id"],nations=r["nations"],from_id=r["from_id"],to_id=r["to_id"],reason=str(e),previous_route=r))
        else:retained.append(r)
    for r in retained+new:
        if hits_zone(r["points"]) or hits_zone(r["return_points"]):raise ValueError("Active route intersects northern exclusion: "+r["id"])
    return new,replace,dict(western_port=western["site_name"],tharras_port=tharras["site_name"],pirate_seat=seat["site_name"],
        tharras_gateway_id=tharras["id"],tharras_site_id=tharras["site_id"],tharras_port_upgrade_proposed=upgrade,
        eastern_tharras_threshold_u=threshold,deadlands_standoff_mi=settings["deadlands_standoff_mi"]),retained,rerouted,suspended,outer_policy


def render_city(plan,state,settings,path="preview_khordall_circular_capital_v1.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import LightSource
    t,x,y,z,dry,north,south_mask,grade,dredge,centre,axis,south,radius,half,scale=state
    fig,ax=plt.subplots(figsize=(12,10),facecolor="#20282b")
    m=t[-1];shading=np.clip((z-np.nanmin(z))/(max(np.nanmax(z)-np.nanmin(z),1)),0,1)
    gy,gx=np.gradient(z,(t[1]-t[0])*SCALE_FT,(t[1]-t[0])*SCALE_FT)
    shade=np.clip((.83+.55*gx+.3*gy)/np.sqrt(1+gx*gx+gy*gy),.28,1.24)
    rgb=np.clip((np.array([.71,.49,.24])[None,None,:]+.17*shading[:,:,None])*shade[:,:,None],0,1)
    rgb=np.where(dry[:,:,None],rgb,np.array([.12,.24,.31])[None,None,:])
    # Both bank reservations remain anchored to surveyed dry terrain.
    for mask,col in ((north,[.78,.61,.37]),(south_mask,[.69,.50,.29])):
        rgb[mask]=.55*rgb[mask]+.45*np.asarray(col)
    rgb[dredge]=[.10,.30,.38]
    ax.imshow(rgb,extent=[-m,m,m,-m],interpolation="bilinear")
    levels=np.arange(50,np.nanmax(z)+1,50)
    if len(levels):
        ax.contour(x,y,np.ma.masked_where(~dry,z),levels=levels,colors="#2e2720",linewidths=.45,alpha=.45)
    for mask in (north,south_mask):
        ax.contour(x,y,mask.astype(float),levels=[.5],colors="#f2cf91",linewidths=1.,alpha=.85)
    ax.add_patch(Circle((0,0),radius,fill=False,ec="#ffe8ad",lw=2,ls="--",zorder=5))
    def local(uv):
        p=np.asarray(uv)*scale-centre
        return np.c_[p@axis,p@south]
    for line in plan["street_reservations"]:
        p=local(line["points"])
        color="#f2d5a0" if not line["needs_grading_review"] else "#df9a6a"
        if line["kind"]=="waterfront_promenade":color="#ffefbd"
        ax.plot(p[:,0],p[:,1],c=color,lw=2 if line["kind"]=="waterfront_promenade" else 1.15,
                ls="--" if line["needs_grading_review"] else "-",zorder=6)
    # Planned waterfront parcels before streets and bridges. Blue areas are
    # explicitly proposed excavations, not existing open water in the DEM.
    for yard in plan["shipyard_reservations"]:
        ax.add_patch(Polygon(local(yard["footprint_uv"]),facecolor="#b6a17e",edgecolor="#f6d299",lw=1.,alpha=.95,zorder=5.1))
        ax.add_patch(Polygon(local(yard["proposed_basin_uv"]),facecolor="#1b5265",edgecolor="#a7dbdf",lw=.95,zorder=6.4))
    colors={"warehouse":"#7b4636","chandlery_market":"#b77349","workshop":"#835947","row_housing":"#d8ac77","shipyard_workshop":"#684d43"}
    if plan["building_footprints"]:
        footprints=[local(b["polygon_uv"]) for b in plan["building_footprints"]]
        ax.add_collection(PolyCollection(footprints,facecolors=[colors[b["use"]] for b in plan["building_footprints"]],
            edgecolors="#41382f",linewidths=.23,alpha=.94,zorder=6.2))
    for b in plan["promenade_bridge_reservations"]:
        q=local(b["deck_polygon_uv"])
        ax.add_patch(Polygon(q,facecolor="#f6e0ad",edgecolor="#655c43",lw=.23,zorder=7.8))
    for promenade in plan["promenade_reservations"]:
        for seg in promenade["segments"]:
            if seg["kind"]=="promenade_gap_requires_survey":
                q=local(seg["points"])
                ax.plot(*q.T,color="#fa8d80",lw=1.4,ls=":",zorder=7.6)
    for b in plan["bridge_reservations"]:
        p=local(b["points"])
        ax.plot(*p.T,color="#312d27",lw=8,solid_capstyle="butt",zorder=8)
        ax.plot(*p.T,color="#ead8b0",lw=5,solid_capstyle="butt",zorder=9)
        ax.text(np.mean(p[:,0]),np.max(p[:,1])+.042*radius,b["name"].replace(" bridge",""),fontsize=8,
                color="#fff1c8",ha="center",va="top",zorder=10)
    cut=local(plan["canal_cut_uv"])
    ax.plot(cut[:,0],cut[:,1],c="#7cc5d2",lw=1.3,ls=":",zorder=7)
    ax.text(0,-.73*radius,"NORTH BANK",c="#fff2d1",ha="center",weight="bold",fontsize=13,zorder=11,
            bbox=dict(facecolor="#29251d",alpha=.58,edgecolor="none",pad=5))
    ax.text(0,.73*radius,"SOUTH BANK",c="#fff2d1",ha="center",weight="bold",fontsize=13,zorder=11,
            bbox=dict(facecolor="#29251d",alpha=.58,edgecolor="none",pad=5))
    for p,name,sign in ((cut[0],"West harbour",-1),(cut[-1],"East harbour",1)):
        ax.annotate(name,p,xytext=(sign*10,-14),textcoords="offset points",
            ha="right" if sign<0 else "left",color="#d7f5f1",weight="bold",fontsize=10,
            arrowprops=dict(arrowstyle="-",color="#a9dfea"))
    # Actual compass in canal-aligned image; the geographic north vector has
    # projections onto both rotated axes.
    north_vector=np.array([-axis[1],-south[1]])
    start=np.array([-m*.88,-m*.85]);end=start+north_vector*.16*m
    ax.annotate("N",xy=end,xytext=start,ha="center",va="center",color="white",
                arrowprops=dict(arrowstyle="-|>",color="white",lw=1.8))
    # Physical scale bar (one quarter mile where it fits, otherwise shorter).
    d=.25 if radius>=.16 else .05
    ax.plot([-.85*m,-.85*m+d],[.88*m,.88*m],c="white",lw=3)
    ax.text(-.85*m+d/2,.88*m-.03*m,f"{d:.2f} mi",c="white",ha="center",va="bottom",fontsize=9)
    ax.set_xlim(-m,m);ax.set_ylim(m,-m);ax.set_aspect("equal");ax.axis("off")
    ax.set_title(f"Khordall — circular canal capital\n{plan['diameter_mi']:.2f} mi planned diameter • {len(plan['bridge_reservations'])} bridges • {len(plan['shipyard_reservations'])} private boatyards",color="white",fontsize=16,pad=22)
    handles=[Line2D([0],[0],c="#ffe8ad",ls="--",label="Circular planning boundary"),
             Line2D([0],[0],c="#f2d5a0",label="Street/quay reservation"),
             Line2D([0],[0],c="#df9a6a",ls="--",label="Grade/terrace review"),
             Line2D([0],[0],c="#ead8b0",lw=5,label="Proposed bridge"),
             Line2D([0],[0],marker="s",c="#b77349",ls="None",label="Building rows"),
             Line2D([0],[0],marker="s",c="#1b5265",markeredgecolor="#a7dbdf",ls="None",label="Private boat basin")]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.02),ncol=2,fontsize=9)
    fig.text(.5,.005,"Concept survey on "+("native DEM" if plan["footprint_grid"]["native_dem_sampled"] else "planning terrain")+
        " • terrain, bridge clearance and grading not yet engineered",ha="center",color="#d7d0c5",fontsize=9)
    fig.savefig(path,dpi=175,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def render_boatyard_detail(plan,state,settings,path="preview_khordall_boatyard_frontage_v1.png"):
    """Close-up of an actual planned waterfront block, not a generic sketch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Rectangle
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    t,x,y,z,dry,north,south_mask,grade,dredge,centre,axis,south,radius,half,scale=state
    def local(q):
        p=np.asarray(q)*scale-centre
        return np.c_[p@axis,p@south]
    parcels=plan["shipyard_reservations"]
    if not parcels:
        fig,ax=plt.subplots(figsize=(10,4),facecolor="#20282b")
        ax.set_axis_off();ax.text(.5,.5,"No boatyard lots passed this terrain survey.\nReview boatyard dimensions and local DEM.",transform=ax.transAxes,
            ha="center",va="center",color="#fff0cf",fontsize=15)
        fig.savefig(path,dpi=150,facecolor=fig.get_facecolor());plt.close(fig);return
    fw=plan["boatyard_summary"]["proposed_dimensions_scale_factor"]/SCALE_FT
    pitch=(settings["boatyard_frontage_ft"]+settings["boatyard_spacing_ft"])*fw
    depth=settings["boatyard_depth_ft"]*fw
    centers=np.array([local(q["footprint_uv"])[:4,0].mean() for q in parcels])
    # Choose the densest cluster within an approximately six-lot detail panel.
    # Prefer both banks; avoid the span of any large cross-canal bridge.
    reach=3.2*pitch
    major_x=[local(q["points"])[:,0].mean() for q in plan["bridge_reservations"]]
    def score(q):
        n=sum(abs(centers-q)<reach)
        return n-3*sum(abs(q-a)<reach for a in major_x)
    mid=max(centers,key=score)
    x0,x1=max(-radius,mid-reach),min(radius,mid+reach)
    ym=half+depth+settings["waterfront_street_gap_ft"]*fw*2.8
    fig,ax=plt.subplots(figsize=(12,8),facecolor="#20282b")
    m=t[-1]
    relief=np.clip((z-np.nanmin(z))/max(np.nanmax(z)-np.nanmin(z),1),0,1)
    rgb=np.clip(np.array([.72,.59,.38])[None,None,:]+.12*relief[:,:,None],0,1)
    rgb[~dry]=[.12,.28,.35];rgb[dredge]=[.12,.34,.43]
    ax.imshow(rgb,extent=[-m,m,m,-m],interpolation="bilinear")
    cut=local(plan["canal_cut_uv"])
    ax.add_patch(Rectangle((cut[0,0],-half),cut[-1,0]-cut[0,0],2*half,facecolor="#215465",edgecolor="#a8d2cf",lw=.65,zorder=2))
    for q in parcels:
        outer=local(q["footprint_uv"]);basin=local(q["proposed_basin_uv"])
        ax.add_patch(Polygon(outer,facecolor="#cfbb91",edgecolor="#7c674c",linewidth=.75,zorder=3))
        ax.add_patch(Polygon(basin,facecolor="#215465",edgecolor="#aacdcb",linewidth=.95,zorder=4))
        p=local(q["private_access_path_uv"]);ax.plot(*p.T,c="#eee0be",lw=1.0,zorder=4.7)
    for q in plan["building_footprints"]:
        poly=local(q["polygon_uv"])
        if np.max(poly[:,0])<x0 or np.min(poly[:,0])>x1 or np.min(abs(poly[:,1]))>ym:continue
        private=q["use"]=="shipyard_workshop"
        ax.add_patch(Polygon(poly,facecolor="#77513c" if private else "#c18f64",edgecolor="#4b392a",lw=.65,zorder=5))
    for walk in plan["promenade_reservations"]:
        for seg in walk["segments"]:
            p=local(seg["points"]);w=seg["width_ft"]/SCALE_FT
            if seg["kind"]=="promenade":
                ax.add_patch(Rectangle((min(p[:,0]),p[:,1].mean()-w/2),abs(p[-1,0]-p[0,0]),w,facecolor="#efe1bb",edgecolor="#ab936b",lw=.35,zorder=6))
            elif seg["kind"]=="promenade_gap_requires_survey":
                ax.plot(*p.T,c="#eb8175",lw=1.35,ls=":",zorder=6)
    for q in plan["promenade_bridge_reservations"]:
        p=local(q["deck_polygon_uv"]);ax.add_patch(Polygon(p,facecolor="#e9bb76",edgecolor="#694e32",lw=.8,zorder=7))
        a,b=np.min(p[:,0]),np.max(p[:,0]);yc=np.mean(p[:4,1]);w=q["deck_width_ft"]/SCALE_FT
        ax.plot([(.5*(a+b))]*2,[yc-w/2,yc+w/2],c="#725a3f",ls="--",lw=.9,zorder=7.2)
    for q in plan["street_reservations"]:
        if q["kind"]!="boatyard_service_lane":continue
        p=local(q["points"]);ax.plot(*p.T,c="#f1dcb0",lw=2.5,zorder=6)
    for q in plan["bridge_reservations"]:
        p=local(q["points"]);ax.plot(*p.T,c="#f0d8a8",lw=6,zorder=8)
    # Illustrate that a vessel approaches through one opening (plan geometry,
    # not a claimed navigating vessel size).
    examples=[q for q in parcels if q["bank"]=="south" and x0+pitch<local(q["launch_mouth_uv"])[:,0].mean()<x1-pitch]
    if examples:
        example=min(examples,key=lambda q:abs(local(q["launch_mouth_uv"])[:,0].mean()-mid))
        cx=local(example["launch_mouth_uv"])[:,0].mean()
        ax.annotate("",xy=(cx,half+depth*.37),xytext=(cx,half*.2),
            arrowprops=dict(arrowstyle="-|>",lw=1.8,color="#e9f8ef",linestyle="--"),zorder=9)
    ax.text(mid,0,"CANAL",color="#e5f2ee",ha="center",va="center",fontsize=12,weight="bold",
        bbox=dict(facecolor="#215465",edgecolor="none",pad=3),zorder=10)
    ax.set_xlim(x0,x1);ax.set_ylim(ym,-ym);ax.set_aspect("equal");ax.set_axis_off()
    ax.set_title("Khordall — proposed private boatyards and public promenade",color="white",fontsize=16,pad=16)
    handles=[Line2D([0],[0],marker="s",c="#77513c",ls="None",label="Individual boatyard building"),
             Line2D([0],[0],marker="s",c="#215465",ls="None",label="Private boat basin"),
             Line2D([0],[0],c="#efe1bb",lw=5,label="Public canal-side promenade"),
             Line2D([0],[0],c="#e9bb76",lw=5,label="Opening pedestrian bridge (closed)"),
             Line2D([0],[0],c="#f1dcb0",lw=2,label="Rear service lane"),
             Line2D([0],[0],c="#eb8175",ls=":",label="Walkway segment requiring survey")]
    ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.04),ncol=2,fontsize=9)
    fig.savefig(path,dpi=180,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def render_world(old,z,nation,nations,new,settings,env,path="preview_transport_world_v7.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    from matplotlib.colors import to_rgb
    w,h=old["world_width_mi"],old["world_height_mi"];aspect=h/w
    ph,pw=z.shape;pw=min(pw,1800);ph=round(pw*aspect)
    zz=G.resize(z,pw,ph,Image.Resampling.BILINEAR);nn=G.resize(nation,pw,ph,Image.Resampling.NEAREST)
    land=zz>0;pal=np.tile(to_rgb("#c1b39b"),(256,1))
    for n in nations:pal[int(n["id"])]=to_rgb(n["colour"])
    gy,gx=np.gradient(gaussian_filter(np.where(land,zz,0),1),h/ph*SCALE_FT,w/pw*SCALE_FT)
    shade=np.clip((.78+.45*gx+.45*gy)/np.sqrt(1+gx*gx+gy*gy),.18,1.15)
    rgb=np.clip(pal[nn]*shade[:,:,None]+.06,0,1)
    water=np.array([.14,.29,.34])[None,None,:]*(1-.40*np.clip(-zz/5000,0,1)[:,:,None])
    rgb=np.where(land[:,:,None],rgb,water)
    fig,ax=plt.subplots(figsize=(18,12),facecolor="#20282b")
    ax.imshow(rgb,extent=[0,1,aspect,0])
    core,r=env.base.fields(pw,ph);void=env.void_mask(pw,ph)&~land
    overlay=np.zeros((ph,pw,4));overlay[:,:,:3]=[.64,.23,.49];overlay[:,:,3]=np.maximum(.65*r,.25*void)
    overlay[core,:3]=[.87,.23,.22];overlay[core,3]=.65
    ax.imshow(overlay,extent=[0,1,aspect,0])
    # Keep the original prevailing wind field visible; alternate weather
    # exposure is separately audited for each convoy in the JSON.
    wu,wv=np.meshgrid(np.linspace(.025,.975,24),np.linspace(.035,.965,18))
    a,b=env.sample(wu,wv);strength=np.hypot(a,b)
    fac=.025*np.clip(strength/env.wind_ref,.2,1.4)/np.maximum(strength,1e-8)
    m=~land[(wv*ph).astype(int),(wu*pw).astype(int)]
    ax.quiver(wu[m],wv[m]*aspect,(a*fac)[m],(b*fac)[m],angles="xy",scale_units="xy",
        scale=1,color="#d4e6e5",alpha=.28,width=.0011,headwidth=3.5,zorder=2.3)
    for i,c in enumerate(env.vents,1):
        u,v=c["uv"]
        ax.scatter(u,v*aspect,s=24,marker="X",c="#ffb0a1",linewidths=0,zorder=6)
        ax.annotate(c["name"].replace("Smoke Circle","Circle"),(u,v*aspect),xytext=(4,-9),textcoords="offset points",
            color="#ffcfbd",fontsize=8,zorder=6)
    def split(p):
        out=[];cur=[]
        for u,v in p:
            y=v*aspect
            if cur and abs(cur[-1][0]-u)>.5:
                pu,pv=cur[-1];uu=u+(1 if pu>u else -1);border=1 if pu>u else 0
                yy=pv+(y-pv)*(border-pu)/(uu-pu)
                out.append(cur+[(border,yy)]);cur=[(1-border,yy)]
            cur.append((u,y))
        if len(cur)>1:out.append(cur)
        return out
    old_routes=[q for q in old["shipping_routes"] if q["id"] not in {r["id"] for r in new}]
    for key in ("points","return_points"):
        rows=[seg for r in old_routes for seg in split(r[key])]
        ax.add_collection(LineCollection(rows,colors="#80bbc0",linewidths=.55,alpha=.35,linestyles="solid" if key=="points" else "dashed",zorder=3))
    ax.add_collection(LineCollection([seg for r in old["road_segments"] for seg in split(r["points"])],colors="#d6c29a",linewidths=.65,alpha=.65,zorder=4))
    cu,cv=settings["no_travel_zone_uv"];ru,rv=settings["no_travel_zone_radii_uv"]
    ax.add_patch(Ellipse((cu,cv*aspect),2*ru,2*rv*aspect,facecolor="#965052",edgecolor="#f2a49a",alpha=.65,ls="--",lw=1.8,zorder=2.4))
    ax.text(cu,cv*aspect,"Northern no-travel zone",ha="center",va="center",color="#f2ccdf",fontsize=10,zorder=2.5)
    for s in old["settlements"]:
        u,v=s["uv"];ax.scatter(u,v*aspect,s=6,c="#fff2cc",zorder=5,alpha=.85,linewidths=0)
    for r in new:
        for key in ("points","return_points"):
            rows=split(r[key])
            ax.add_collection(LineCollection(rows,colors="#ffcc79",linewidths=2.9 if key=="points" else 1.7,
                linestyles="solid" if key=="points" else "dashed",alpha=.92,zorder=6))
    # Indicate continuation explicitly at both sides of the map. This
    # avoids mistaking the wrap for two disconnected shipping routes.
    seam_marks=[]
    for r in new[:1]:
        for uvy in (split(r["points"]),):
            for seg in uvy:
                for u,y in (seg[0],seg[-1]):
                    if abs(u)<1e-8 or abs(u-1)<1e-8:
                        seam_marks.append((u,y))
    for u,y in seam_marks:
        ax.annotate("to east edge" if u==0 else "from west edge",(u,y),
            xytext=(7 if u==0 else -7,9),textcoords="offset points",
            ha="left" if u==0 else "right",color="#ffdf9c",weight="bold",fontsize=9,
            bbox=dict(facecolor="#222c31",alpha=.82,edgecolor="none",pad=2),zorder=10)
    # Label actual stops; shared route trunk highlighted once; two distinct feeders.
    gates={g["id"]:g for g in old["gateways"]};seen=set()
    for r in new:
        for j,k in enumerate(r["ordered_gateway_ids"]):
            if k in seen:continue
            seen.add(k);g=gates[k];u,v=g["approach_uv"]
            if g.get("canal_mouth"):continue
            name=g["site_name"]; n=g["nation_id"]
            if g["site_kind"]=="pirate_seat":name="Pirate Seat • customs"
            elif n==11:name="East Tharras • proposed freight harbour" if old.get("proposed_east_tharras_freight_port") else "East Tharras • convoy terminus"
            elif n==7:name="Brythos • convoy departure"
            elif n==8:name="West Khordall • supply port"
            ax.scatter(u,v*aspect,c="#ffdb8e",edgecolor="#27241d",s=45,linewidth=.8,zorder=8)
            ax.annotate(name,(u,v*aspect),xytext=(5,7),textcoords="offset points",color="#fff1d0",fontsize=9,zorder=10,
                bbox=dict(facecolor="#222c31",alpha=.77,edgecolor="none",pad=2))
    cp=np.asarray(old["canal_survey"]["excavation_points"]);mid=cp.mean(axis=0)
    ax.plot(cp[:,0],cp[:,1]*aspect,c="#ff83d1",lw=4,zorder=9)
    ax.annotate("Canal capital",(mid[0],mid[1]*aspect),xytext=(-6,-14),textcoords="offset points",ha="right",color="#ffcaec",weight="bold",fontsize=10,zorder=10)
    ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(aspect,0);ax.set_aspect("equal")
    ax.set_title("Pagurath — western wraparound convoy and eastern Deadlands passage",color="white",fontsize=20)
    ax.legend(handles=[Line2D([0],[0],c="#ffcc79",lw=3,label="Scheduled canal convoy"),
        Line2D([0],[0],c="#ffcc79",ls="--",label="Return route"),Line2D([0],[0],c="#80bbc0",label="Other active shipping"),
        Line2D([0],[0],c="#ff83d1",label="Surveyed canal cut"),
        Line2D([0],[0],c="#dfa2c7",ls="--",label="Northern no-travel zone")],loc="upper center",bbox_to_anchor=(.5,-.025),ncol=3)
    fig.savefig(path,dpi=150,facecolor=fig.get_facecolor(),bbox_inches="tight");plt.close(fig)

def run(loader=None):
    old=read("world_transport_plan_v6.json")
    civilisation=read("world_civilisation_plan_v7.json")
    if old["canal_survey"].get("status")!="proposed_navigable_cut_not_built":
        raise ValueError("Run stage24 successfully before planning the capital.")
    if not Path(RULES_FILE).exists():
        prev=next((read(f) for f in ("world_canal_capital_rules_v3.json","world_canal_capital_rules_v2.json") if Path(f).exists()),{})
        new_defaults={**DEFAULTS,**{k:v for k,v in prev.items() if k in DEFAULTS and (Path("world_canal_capital_rules_v3.json").exists() or not k.startswith(("boatyard_","promenade_")))}}
        write(RULES_FILE,new_defaults)
    settings={**DEFAULTS,**read(RULES_FILE)}
    cfg=read(G.RULE_FILE);cfg["refinements"]={**G.REFINEMENTS,**read(G.REFINEMENT_FILE)}
    settings["plume_block_threshold"]=cfg["plume_block_threshold"]
    width_hint=civilisation.get("planning_width",2560)
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=(loader or G.load_terrain)(width_hint)
    if abs(width-old["world_width_mi"])>.001 or abs(height-old["world_height_mi"])>.001:
        raise ValueError("Terrain and accepted transport plan do not match.")
    print("Surveying circular two-bank capital on preserved canal alignment...",flush=True)
    city,state=plan_city(old,z,nation,hydro,settings)
    print("Capital:",city["diameter_mi"],"mi diameter,",len(city["bridge_reservations"]),"major bridge reservations,",
          len(city["building_footprints"]),"building footprints,",city["boatyard_summary"],flush=True)
    env=G.WeatherEnsemble(width,height,cfg,meta)
    print("Rebuilding the sea-only graph (existing roads and settlement locations retained)...",flush=True)
    sea,valid,weather,smoke,extra,exclusion,depthrisk,offrisk,deadland_distance=route_graph(old,z,nation,hydro,fine_block,env,settings)
    print("Routing protected freight in both directions...",flush=True)
    new,replace,ports,retained,rerouted,suspended,outer_policy=build_freight(old,sea,valid,weather,smoke,extra,settings,deadland_distance)
    # Replace two main trade services and reroute or suspend any old lanes
    # that enter the new northern exclusion. Roads and settlements stay in place.
    plan=dict(old,version=7,status="proposed_city_and_convoy_plan_not_built")
    plan["shipping_routes"]=retained+new
    plan["canal_capital_plan"]=city
    if ports["tharras_port_upgrade_proposed"]:
        plan["proposed_east_tharras_freight_port"]=dict(site_id=ports["tharras_site_id"],gateway_id=ports["tharras_gateway_id"],
            name=ports["tharras_port"],status="existing_coastal_settlement_proposed_freight_harbour_upgrade_not_built")
        civilisation["proposed_east_tharras_freight_port"]=plan["proposed_east_tharras_freight_port"]
    plan["exclusions"]=[*old["exclusions"],dict(kind="northern_no_travel_zone",coordinate_space="raster_uv",uv=settings["no_travel_zone_uv"],
        radii_uv=settings["no_travel_zone_radii_uv"],status="hard_regular_shipping_exclusion_editable",
        reason="No travel between northern Khordall and the Forest Isles")]
    plan["canal_convoy_audit"]=dict(required_services=[r["id"] for r in new],replaced_direct_routes=replace,
        ordered_stops=ports,policy="Brythos calls at Pirate Seat, then canal; both services exit western Khordall via western map edge, re-enter from the east, skirt the eastern Deadlands and sail north to east Tharras; no Deadlands port call",
        northern_exclusion_audit=dict(rerouted_ids=rerouted,suspended_routes=suspended,active_intersections=0),
        outer_navigation_policy=outer_policy,
        depth_model="penalty from original bathymetry and coastal distance; mutual sea safety rules and northern hard exclusion",
        sailing_model="wind polar, assisted headwind cap and weather holds; verified single wraparound crossing per outward and return trunk",
        route_metrics=[{k:r[k] for k in ("id","nations","length_mi","return_length_mi","planned_route_risk","direct_non_canal_comparison","weather_hold_in","ordered_stop_names")} for r in new])
    plan["canal_survey"]=dict(old["canal_survey"])
    plan["canal_survey"]["scheduled_international_convoys"]=[r["id"] for r in new]
    plan["canal_survey"]["other_shipping_links_using_canal"]=sum(r["kind"]!="canal_passage" and (r.get("uses_proposed_canal") or r.get("return_uses_proposed_canal")) for r in plan["shipping_routes"])
    plan["customs_audit"]=dict(old["customs_audit"],customs_routes=sum(bool(r.get("pirate_customs_required")) for r in plan["shipping_routes"]),added_capital_convoys=len(new))
    # Bridge and road reservations intentionally do not become world road edges
    # until actual grade/clearance engineering; existing cross-cut roads retain
    # their previous "needs bridge" flags.
    for p in (plan,civilisation):
        for site in p["settlements"]:
            if site["id"]==city["capital_id"]:
                site["planned_city_centre_uv"]=city["centre_uv"]
                site["capital_plan_id"]="khordall-circular-capital-v1"
                site["planned_urban_radius_mi"]=city["radius_mi"]
        p["canal_capital_plan_ref"]="world_canal_capital_v1.json"
    civilisation["version"]=8
    write("world_canal_capital_v1.json",city)
    write("world_civilisation_plan_v8.json",civilisation)
    write("world_transport_plan_v7.json",plan)
    write("world_canal_convoy_summary_v1.json",plan["canal_convoy_audit"])
    print(json.dumps(plan["canal_convoy_audit"],indent=2),flush=True)
    del sea,valid,weather,smoke,extra,exclusion,depthrisk,offrisk,deadland_distance
    render_city(city,state,settings)
    render_boatyard_detail(city,state,settings)
    render_world(plan,z,nation,nations,new,settings,env)
    print("Done. The accepted plans, original terrain, and Foundry files were not overwritten.",flush=True)

if __name__=="__main__":
    run()
