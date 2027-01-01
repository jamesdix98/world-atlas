"""Pagurath geography refinement: coastal settlements, inland capital, canal and Tharras winds.

Run beside 18_plan_civilisation.py, 19_plan_transport.py, original
elevation_5ft.tif, wind_field.json and existing nation/landmark JSON files.

Real wind vectors are required. Hazard extents are provisional unless authored
in world_geography_rules.json or world_smoke_zones.json.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import math
import numpy as np
from collections import defaultdict
from scipy.ndimage import gaussian_filter, uniform_filter, distance_transform_edt, map_coordinates, label
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from PIL import Image

def import_script(name, path):
    spec=importlib.util.spec_from_file_location(name,Path(path))
    if spec is None or not Path(path).exists():
        raise FileNotFoundError(f"Keep this script next to {path}")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

# Same editable settlement density and transport graph helpers as earlier.
C=import_script("civilisation_previous","18_plan_civilisation.py")
T=import_script("transport_previous","19_plan_transport.py")
read=T.read
write=T.write
resize=T.resize
periodic_distance=T.periodic_distance
planar_dist=T.planar_dist
path_length=T.path_length
rank=T.rank
port_site=T.port_site
road_style=T.road_style
FORESTS=T.FORESTS
MAX_SITE_SNAP_MI=.20
MAX_LANDING_GAP_MI=.50
SEA_WIDTH=1024
SEED=1644
RULE_FILE="world_geography_rules.json"
REFINEMENT_FILE="world_geography_refinements.json"
REFINEMENTS={
    "pirate_northern_fraction":0.30, "pirate_western_fraction":0.70,
    "saheer_max_coast_mi":0.45, "saheer_max_elevation_ft":450,
    "tharras_exposure_limit":0.46,
    "tharras_wind_target_uv":[0.635,0.355],
    "tharras_wind_halfwidth_mi":5.0,
    "canal_search_mi":1.8, "canal_max_length_mi":3.0,
    "canal_min_detour_ratio":2.0, "canal_min_saving_mi":2.0
}
# These exact centres come from smokeVents in the user's existing World Atlas
# JS, not from guessing locations in the preview. Sizes and plume distances
# are explicitly provisional planning assumptions, not sprite dimensions.
VENTS=[
    {"name":"Smoke Circle 1","uv":[.268,.640],"core_radius_mi":2.0,"plume_length_mi":10},
    {"name":"Smoke Circle 2","uv":[.125,.252],"core_radius_mi":2.0,"plume_length_mi":12},
    {"name":"Smoke Circle 3","uv":[.715,.317],"core_radius_mi":2.0,"plume_length_mi":10},
    {"name":"Smoke Circle 4","uv":[.755,.349],"core_radius_mi":2.0,"plume_length_mi":10},
    {"name":"Smoke Circle 5","uv":[.848,.708],"core_radius_mi":2.5,"plume_length_mi":13},
    {"name":"Void Sea Circle","uv":[.500,.568],"core_radius_mi":5.0,"plume_length_mi":18},
]
DEFAULT={
    "version":1,
    "smoke_coordinate_space":"scene_uv",
    "smoke_centres_source":"World Atlas JS smokeVents; names and extents provisional",
    "vents":VENTS,
    "void_exclusion":{"uv":[.50,.51],"radius_uv":[.12,.30],"status":"provisional_sea_only"},
    "wind_coordinate_space":"scene_uv",
    "plume_block_threshold":.72,
    "settlement_exposure_limit":.30,
    "road_max_grade_pct":{"default":10,"1":9,"3":20,"4":20,"5":20,"6":20,"7":10,"8":9,"9":16,"11":12,"13":15},
    "notes":"Wind vectors are relative animation units (not knots). Plumes are steady planning samples, not a weather forecast. Edit radii and lengths after review."
}

def load_terrain(work_width):
    import rasterio
    from rasterio.enums import Resampling
    print("Reading original elevation_5ft.tif (not the display binary)...",flush=True)
    meta=read("world_nation_meta.json")
    nations=read("world_nations.json")["nations"]
    orig=np.load("world_nation_mask.npy",allow_pickle=False)
    if orig.shape!=(int(meta["rows"]),int(meta["cols"])):
        raise ValueError("Nation mask size does not match metadata")
    width=float(meta["world_width_mi"]);height=float(meta["world_height_mi"])
    with rasterio.open("elevation_5ft.tif") as src:
        if abs(src.width/src.height-orig.shape[1]/orig.shape[0])>.01:
            raise ValueError("Elevation and political raster aspect ratios do not match")
        w=min(work_width,src.width//2);h=round(src.height*w/src.width)
        # Twice the routing resolution: peak subcell grades retained rather
        # than smoothed away by the display grid. Elevation data is in feet.
        fine=src.read(1,out_shape=(h*2,w*2),resampling=Resampling.bilinear,masked=True).astype(np.float32).filled(np.nan)
    if not np.any(np.isfinite(fine)&(fine>0)):
        raise ValueError("No positive elevation in original raster")
    fd_x=width/(2*w)*5280;fd_y=height/(2*h)*5280
    grade=np.zeros(fine.shape,np.float32)
    # Pairwise land-only slopes. Do not interpret a land-to-ocean depth jump
    # as an inland cliff. No smoothing of slopes.
    land=np.isfinite(fine)&(fine>0)
    shifted=np.roll(fine,-1,axis=1)
    g=np.where(land&np.roll(land,-1,axis=1),np.abs(shifted-fine)*100/fd_x,0).astype(np.float32)
    np.maximum(grade,g,out=grade);np.maximum(grade,np.roll(g,1,axis=1),out=grade)
    del shifted,g
    g=np.where(land[:-1]&land[1:],np.abs(fine[1:]-fine[:-1])*100/fd_y,0).astype(np.float32)
    grade[0]=np.hypot(grade[0],g[0])
    grade[-1]=np.hypot(grade[-1],g[-1])
    grade[1:-1]=np.hypot(grade[1:-1],np.maximum(g[:-1],g[1:]))
    del g
    peak=grade.reshape(h,2,w,2).max(axis=(1,3))
    avg=grade.reshape(h,2,w,2).mean(axis=(1,3))
    # Average only valid elevations; preserve marine/land fractions separately.
    z=resize(fine,w,h,Image.Resampling.BILINEAR).astype(np.float32)
    fine_land=land.reshape(h,2,w,2).mean(axis=(1,3)).astype(np.float32)
    fine_block=(~np.isfinite(fine)|land).reshape(h,2,w,2).any(axis=(1,3))
    del fine,grade,land
    nation=resize(orig.astype(np.uint8),w,h,Image.Resampling.NEAREST)
    del orig
    # Coastline classification comes from the actual DEM. IDs from stage 17
    # stay put; newly exposed subcells without a label remain unassigned.
    nation[(z<=0)|~np.isfinite(z)]=0
    hydro=np.zeros((h,w),np.uint8)
    if Path("hydro_mask.tif").exists():
        with rasterio.open("hydro_mask.tif") as src:
            raw=src.read(1)
        for k in (1,2):
            hydro[resize((raw==k).astype(np.uint8)*255,w,h,Image.Resampling.BOX)>0]=k
        del raw
    else:print("WARNING: hydro_mask.tif absent; no freshwater/bridge layer.",flush=True)
    print(f"Terrain {w}x{h}; slope samples {2*w}x{2*h}; "
          f"routing cell {width/w*5280:.0f} ft; subcell {fd_x:.0f} ft",flush=True)
    return z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height

class Environment:
    def __init__(self,width,height,rules,meta):
        self.width=width;self.height=height;self.rules=rules
        # Exact same square scene rectangle used by sampleWindAt/elevation
        # in World Atlas; derive it from the elevation metadata when present.
        em=read("elevation_meta.json") if Path("elevation_meta.json").exists() else {}
        ratio=height/width
        self.nw=float(em.get("norm_w",1.0));self.nh=float(em.get("norm_h",ratio))
        self.xoff=float(em.get("x_off",(1-self.nw)*.5));self.yoff=float(em.get("y_off",(1-self.nh)*.5))
        if not (self.nw>0 and self.nh>0 and abs(self.nw-1)<.01 and abs(self.nh/self.nw-ratio)<.01):
            raise ValueError("Scene-to-raster metadata mismatch: check elevation_meta.json")
        if not Path("wind_field.json").exists():
            raise FileNotFoundError("wind_field.json is required. Copy the real Atlas wind map into this folder.")
        wf=read("wind_field.json")
        self.wx=np.asarray(wf["vx"],np.float32);self.wy=np.asarray(wf["vy"],np.float32)
        if self.wx.ndim!=2 or self.wx.shape!=self.wy.shape or min(self.wx.shape)<2 or not np.isfinite(self.wx).all() or not np.isfinite(self.wy).all():
            raise ValueError("wind_field.json must contain finite rectangular vx and vy arrays (same dimensions)")
        if rules.get("wind_coordinate_space") not in ("scene_uv","raster_uv"):
            raise ValueError("wind_coordinate_space must be scene_uv or raster_uv")
        self.scene_wind=rules["wind_coordinate_space"]=="scene_uv"
        # vx and vy are direction of motion (towards), as in the existing JS.
        # If in scene units, convert to common physical distances before taking
        # an angle; do not label their magnitude as knots.
        if self.scene_wind:
            self.wx*=width/self.nw;self.wy*=height/self.nh
        else:
            # In raster_uv mode, vx/vy are still assumed normalized displacements.
            self.wx*=width;self.wy*=height
        # Scale reference by actual sampled physical vector magnitudes.
        mag=np.hypot(self.wx,self.wy)
        self.wind_ref=float(np.percentile(mag,85))
        if self.wind_ref<=1e-8:raise ValueError("Wind map has no usable movement")
        self.vents=[]
        for v in rules["vents"]:
            a,b=map(float,v["uv"])
            if rules["smoke_coordinate_space"]=="scene_uv":
                a=(a-self.xoff)/self.nw;b=(b-self.yoff)/self.nh
            elif rules["smoke_coordinate_space"]!="raster_uv":raise ValueError("Unknown smoke coordinate space")
            self.add_vent(v,a,b)
        if len(self.vents)!=6:raise ValueError("Expected six base Smoke Circles")
        # Existing authored hazard file can supply exact circles. For a zone
        # with a nearby centre, replace that matching provisional core; other
        # zones are additive. No assumption about unrecognized smoke_vents.json.
        if Path("world_smoke_zones.json").exists():
            d=read("world_smoke_zones.json")
            if d.get("coordinate_space")!="raster_uv":raise ValueError("world_smoke_zones.json requires raster_uv")
            for v in d.get("zones",[]):
                a,b=map(float,v["uv"])
                j=min(range(len(self.vents)),key=lambda j:planar_dist(self.vents[j]["uv"],[a,b],width,height))
                if planar_dist(self.vents[j]["uv"],[a,b],width,height)<=1:
                    old=self.vents.pop(j);base=dict(old,**v)
                    base["core_radius_mi"]=float(v["radius_mi"])
                else:base=dict(v,core_radius_mi=float(v["radius_mi"]),plume_length_mi=float(v.get("plume_length_mi",10)))
                self.add_vent(base,a,b,authored=True)
        print(f"Wind {self.wx.shape[1]}x{self.wx.shape[0]} vectors; {len(self.vents)} Smoke Circle/exclusion centres",flush=True)
        if Path("smoke_vents.json").exists():
            print("NOTE: smoke_vents.json not interpreted (schema not confirmed); use editable rules or world_smoke_zones.json. Base centres match World Atlas JS.",flush=True)
        # A local lore correction to the prevailing field, not a global
        # reversal. Both sailing and plume integration use sample().
        self.refinement=rules["refinements"]
        self.wind_corridors=[]
        target=np.array(self.refinement["tharras_wind_target_uv"],float)
        for v in self.vents:
            if v["name"] not in ("Smoke Circle 3","Smoke Circle 4") and min(planar_dist(v["uv"],[(q["uv"][0]-self.xoff)/self.nw,(q["uv"][1]-self.yoff)/self.nh],width,height) for q in VENTS[2:4])>1.0:continue
            start=np.array(v["uv"],float)
            delta=(target-start)*[width,height]
            if delta[0]>=0:raise ValueError("Tharras wind target must lie west of circles 3 and 4")
            length=float(np.linalg.norm(delta))
            self.wind_corridors.append((start,delta,length))
            # Extend the transport corridor into the island chain; smoke
            # magnitude still decays with travel distance.
            v["plume_length_mi"]=max(v["plume_length_mi"],length+3)
        self.plumes=[self.trace(v) for v in self.vents]

    def add_vent(self,v,a,b,authored=False):
        if not (0<=a<1 and 0<=b<=1):raise ValueError(f"Smoke centre outside actual map: {v}")
        r=float(v["core_radius_mi"]);l=float(v.get("plume_length_mi",10))
        if not(0<r<self.width/2 and 0<=l<=self.width):raise ValueError("Invalid smoke radius/length")
        self.vents.append(dict(name=v.get("name","Authored smoke exclusion"),uv=[a,b],
            core_radius_mi=r,plume_length_mi=l,
            extent_status="authored" if authored else "provisional"))

    def sample(self,u,v):
        u=np.asarray(u)%1;v=np.asarray(v)
        ru,rv=np.broadcast_arrays(u,v)
        if self.scene_wind:
            u=self.xoff+u*self.nw;v=self.yoff+v*self.nh
        cols=self.wx.shape[1];rows=self.wx.shape[0]
        u,v=np.broadcast_arrays(u,v)
        coords=np.stack([np.clip(v,0,1)*(rows-1),np.clip(u,0,1)*(cols-1)])
        # map_coordinates expects at least one output dimension.
        shp=u.shape;coords=coords.reshape(2,-1)
        x=map_coordinates(self.wx,coords,order=1,mode="nearest",prefilter=False).reshape(shp)
        y=map_coordinates(self.wy,coords,order=1,mode="nearest",prefilter=False).reshape(shp)
        if getattr(self,"wind_corridors",None):
            weights=[];vx=[];vy=[]
            half=float(self.refinement["tharras_wind_halfwidth_mi"])
            for start,delta,L in self.wind_corridors:
                px=((ru-start[0]+.5)%1-.5)*self.width
                py=(rv-start[1])*self.height
                along=(px*delta[0]+py*delta[1])/L
                q=np.clip(along,0,L+3)
                d=np.hypot(px-q*delta[0]/L,py-q*delta[1]/L)
                # Fully corrected in the plume corridor, smooth blend at edges.
                t=np.clip((d-half*.65)/(half*.85),0,1)
                a=1-t*t*(3-2*t)
                weights.append(a);vx.append(a*delta[0]/L);vy.append(a*delta[1]/L)
            mix=np.maximum.reduce(weights)
            ax=np.sum(vx,axis=0);ay=np.sum(vy,axis=0)
            norm=np.maximum(np.hypot(ax,ay),1e-8)
            mag=np.maximum(np.hypot(x,y),self.wind_ref*.4)
            x=x*(1-mix)+mix*mag*ax/norm
            y=y*(1-mix)+mix*mag*ay/norm
        return x,y

    def trace(self,vent):
        u,v=vent["uv"];out=[];L=vent["plume_length_mi"];dist=0.;step=.25
        # Advect the plume downwind with midpoint integration. Width grows and
        # concentration decays with distance; strength changes with local wind.
        while dist<=L+1e-6 and 0<=v<=1:
            a,b=self.sample(u,v);speed=float(np.hypot(a,b))
            r=vent["core_radius_mi"]*.80+.11*dist
            strength=float(np.exp(-dist/max(.1,L*.52)))
            out.append([float(u),float(v),float(r),strength])
            if speed<self.wind_ref*.015 or L==0:break
            ds=min(step,L-dist)
            if ds<=1e-7:break
            um=(u+float(a)/speed*ds/(2*self.width))%1;vm=v+float(b)/speed*ds/(2*self.height)
            a,b=self.sample(um,vm);speed=float(np.hypot(a,b))
            if speed<1e-8:break
            u=(u+float(a)/speed*ds/self.width)%1;v+=float(b)/speed*ds/self.height;dist+=ds
        return out

    def fields(self,w,h):
        """Smoke core + max plume exposure, valid at both land and sea grids."""
        dx=self.width/w;dy=self.height/h
        core=np.zeros((h,w),bool);risk=np.zeros((h,w),np.float32)
        def stamp(u,v,r,strength,hard=False):
            # Work only on a local window; X wraps, Y clamps. Hard disks padded
            # by half-cell diagonal to keep route edges outside the core.
            rr=r+math.hypot(dx,dy)/2 if hard else r*2.5
            xc=u*w-.5;yc=v*h-.5
            xs=np.arange(math.floor(xc-rr/dx),math.ceil(xc+rr/dx)+1)
            ys=np.arange(max(0,math.floor(yc-rr/dy)),min(h,math.ceil(yc+rr/dy)+1))
            d2=((xs[None,:]-xc)*dx)**2+((ys[:,None]-yc)*dy)**2
            ix=np.ix_(ys,xs%w)
            if hard:core[ix] |= d2<=rr**2
            else:risk[ix]=np.maximum(risk[ix],strength*np.exp(-.5*d2/(r*r)))
        for v,plume in zip(self.vents,self.plumes):
            stamp(*v["uv"],v["core_radius_mi"],1,hard=True)
            for a,b,r,s in plume:stamp(a,b,r,s)
        risk[core]=1
        return core,risk

    def wind_fields(self,w,h):
        yy,xx=np.ogrid[:h,:w]
        a,b=self.sample((xx+.5)/w,(yy+.5)/h)
        return a.astype(np.float32),b.astype(np.float32)

    def void_mask(self,w,h):
        q=self.rules["void_exclusion"]
        a,b=q["uv"];rx,ry=q["radius_uv"]
        if not (0<rx<.5 and 0<ry<=1 and 0<=a<1 and 0<=b<=1):raise ValueError("Invalid Void Sea exclusion")
        yy,xx=np.ogrid[:h,:w];d=np.abs((xx+.5)/w-a);d=np.minimum(d,1-d)
        pad=math.hypot(.5/w/rx,.5/h/ry)
        return (d/rx)**2+(((yy+.5)/h-b)/ry)**2<=(1+pad)**2

# Preferred slope caps at the higher-resolution sample scale, percent grade.
# These are design rules, not hard physical maxima for all architecture.
SLOPE_CAP={"port":10,"cove":14,"town":8,"farm":7,"tree":18,
           "salt":9,"monument":20,"wind":12,"platform":0,"pirate_nw":20,
           "tharras_coast":22,"tharras_wind":22,"saheer_coast":20}

def find_hidden_capital(z,nation,land,sea,water,coast,peak,avg,safe,width,height):
    h,w=z.shape;dx=width/w;dy=height/h
    # Largest continuous island only (4-connectivity).
    labels,n=label((nation==12)&(z>0)&np.isfinite(z))
    if not n:return None
    sizes=np.bincount(labels.ravel());sizes[0]=0
    main=labels==int(np.argmax(sizes))
    deepest=float(np.max(coast[main]))
    candidates=main&land&~water&safe&(peak<=20)&(coast>=deepest*.55)
    ids=np.flatnonzero(candidates.ravel())
    if not len(ids):return None
    merit=coast/max(deepest,1e-8)-.035*avg
    ids=ids[np.argsort(merit.ravel()[ids])[::-1]]
    best=None;seen=[]
    # Cast coastal sightlines in 32 bearings to the first marine point.
    # Candidate roof height 80ft, viewer 15ft above sea: provisional.
    angles=np.linspace(0,2*np.pi,32,endpoint=False)
    step=min(dx,dy)*.75
    ds=np.arange(step,math.hypot(width,height)*.5,step)
    for i in ids:
        y,x=divmod(int(i),w)
        if any(math.hypot((x-a)*dx,(y-b)*dy)<.35 for a,b in seen):continue
        seen.append((x,y))
        screened=0;tested=0
        for angle in angles:
            xx=np.rint(x+ds*np.cos(angle)/dx).astype(int)
            yy=np.rint(y+ds*np.sin(angle)/dy).astype(int)
            inside=(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
            xx=xx[inside];yy=yy[inside];dd=ds[inside]
            hit=np.flatnonzero(sea[yy,xx])
            if not len(hit) or hit[0]<2:continue
            j=int(hit[0]);p=dd[:j]/dd[j]
            los=(float(z[y,x])+80)*(1-p)+15*p
            tested+=1
            screened+=int(np.any(z[yy[:j],xx[:j]]>los+15))
        fraction=screened/max(1,tested)
        score=4.0*float(screened==tested and tested>=24)+2.8*fraction+float(merit[y,x])
        if tested>=24 and (best is None or score>best[0]):
            best=(score,y,x,dict(coast_distance_mi=round(float(coast[y,x]),3),
                sampled_coastal_bearings=tested,screened_bearings=screened,
                sampled_screened_fraction=round(fraction,3),
                coastal_visibility_status="all_sampled_bearings_screened" if screened==tested else "partial_screening_needs_survey",
                publicly_accessible=False))
        if len(seen)>=70:break
    return best[1:] if best else None


def plan_settlements(z,hydro,nation,peak,avg,fine_land,nations,width,height,rules,landmarks,areas,env,core,risk):
    h,w=z.shape;dx=width/w;dy=height/h
    rng=np.random.default_rng(SEED)
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation<255)&(hydro!=2)&(fine_land>=.75)
    sea=np.isfinite(z)&(z<=0)&(hydro!=2)&(fine_land==0)
    water=hydro>0
    coast=periodic_distance(sea,dx,dy);fresh=periodic_distance(water&(land|(hydro==2)),dx,dy)
    fresh_score=np.exp(-fresh/.7)
    # Low elevation and locally low relief are separate preferences.
    # Use a broad, land-only mean as an indicator of relative valley/ridge.
    sigma=max(2,.45/dx)
    wt=gaussian_filter(land.astype(np.float32),sigma,mode=("nearest","wrap"))
    local=gaussian_filter(np.where(land,z,0).astype(np.float32),sigma,mode=("nearest","wrap"))/np.maximum(wt,1e-6)
    valley=1/(1+np.exp(np.clip((z-local)/100,-15,15)))
    low=np.exp(-np.maximum(np.nan_to_num(z,nan=0)-60,0)/750)
    coast_score=np.exp(-((coast-.15)/.38)**2)
    # Terrain quality dominates the score; random noise is only tie breaking.
    flat=np.exp(-(peak/7)**2)
    treeflat=np.exp(-(peak/15)**2)
    noise=rng.random(z.shape,dtype=np.float32)*.01
    wx,wy=env.wind_fields(min(512,w),max(1,round(h*min(512,w)/w)))
    wind=resize(np.clip(np.hypot(wx,wy)/env.wind_ref,0,1.5).astype(np.float32),w,h,Image.Resampling.BILINEAR)/1.5
    del wx,wy
    platform_dist=periodic_distance(nation==10,dx,dy)
    scores={
      "tharras_coast":.42*coast_score+.28*treeflat+.18*low+.12*valley,
      "tharras_wind":.32*treeflat+.36*wind+.22*valley+.10*low,
      "saheer_coast":.50*np.exp(-coast/.18)+.30*low+.20*treeflat,
      "port":.35*coast_score+.36*flat+.22*low+.07*fresh_score,
      "cove":.35*coast_score+.35*treeflat+.18*low+.12*valley,
      "town":.48*flat+.23*valley+.17*low+.12*fresh_score,
      "farm":.50*flat+.18*valley+.20*low+.12*fresh_score,
      "tree":.55*treeflat+.23*valley+.12*fresh_score+.10*low,
      "salt":.56*flat+.29*np.exp(-coast/2)+.15*low,
      "monument":.63*treeflat+.24*valley+.13*coast_score,
      "wind":.36*flat+.42*wind+.12*coast_score+.10*low,
      "platform":.6*np.exp(-np.maximum(-np.nan_to_num(z,nan=-10000),0)/180)+.4*np.exp(-platform_dist/.35),
    }
    safe=~core&(risk<=env.rules["settlement_exposure_limit"])
    sites=[];summary=[];occupied=np.zeros((h,w),bool)
    names={int(n['id']):n['name'] for n in nations}
    def reserve(y,x,r):
        rx=math.ceil(r/dx);ry=math.ceil(r/dy)
        ys=np.arange(max(0,y-ry),min(h,y+ry+1));xs=np.arange(x-rx,x+rx+1)
        zone=((ys[:,None]-y)*dy)**2+((xs[None,:]-x)*dx)**2<r*r
        occupied[np.ix_(ys,xs%w)] |= zone
    def add(nid,kind,size,y,x,radius,spacing,manual=False,label=None,uv=None,coverage=None,cap=None):
        u,v=uv if uv is not None else ((x+.5)/w,(y+.5)/h)
        validloc=bool(sea[y,x] if nid==10 else (land[y,x] and nation[y,x]==nid))
        rec=dict(id=(f"manual-{kind}-{nid}-{len(sites)+1}" if manual else f"n{nid}-{kind}-{x}-{y}"),
            name=label or f'{names[nid]} — {kind.replace("_"," ").title()} {1+sum(s["nation_id"]==nid and s["kind"]==kind for s in sites):02d}',
            nation_id=nid,nation=names[nid],kind=kind,size_class=size,manual=manual,
            uv=[round(float(u),7),round(float(v),7)],footprint_radius_mi=radius,
            elevation_ft=round(float(z[y,x]),1) if np.isfinite(z[y,x]) else None,
            grade_pct=round(float(avg[y,x]),2) if land[y,x] else None,
            peak_subcell_grade_pct=round(float(peak[y,x]),2) if land[y,x] else None,
            suitable_footprint_fraction=round(float(coverage),3) if coverage is not None else None,
            max_site_grade_rule_pct=cap,smoke_exposure=round(float(risk[y,x]),3),
            status="authored_approximate" if manual else "terrain_screened_provisional",
            location_matches_planning_mask=validloc,needs_local_survey=True,
            restricted=(nid==12),offshore=bool(sea[y,x]))
        sites.append(rec);reserve(y,x,spacing)
    for a in landmarks.get("settlements",[]):
        nid=int(a["nation_id"]);u,v=map(float,a["uv"])
        if nid not in names or not(0<=u<1 and 0<=v<=1):raise ValueError("Invalid authored landmark")
        x=min(w-1,int(u*w));y=min(h-1,int(v*h))
        add(nid,a["kind"],"capital",y,x,.65,1.65,True,a["name"],[u,v])
    for a in landmarks.get("terrain_features",[]):
        if a.get("kind")=="mine" and "uv" in a:
            u,v=map(float,a["uv"]);x=min(w-1,int(u*w));y=min(h-1,int(v*h))
            add(int(a.get("nation_id",7)),"obsidian_mine","industrial_landmark",y,x,.14,.55,True,a["name"],[u,v])
    # Inland capital: do not publish a port or trade link to it.
    hidden=find_hidden_capital(z,nation,land,sea,water,coast,peak,avg,safe,width,height)
    if hidden:
        y,x,audit=hidden
        add(12,"hidden_capital","capital",y,x,.28,1.4,label="Deadlands hidden capital",cap=20)
        sites[-1].update(audit)
        summary.append(dict(nation_id=12,nation=names[12],kind="hidden_capital",target=1,placed=1,shortfall=0))
    else:
        summary.append(dict(nation_id=12,nation=names[12],kind="hidden_capital",target=1,placed=0,shortfall=1))
    for nid,name in names.items():
        region=nation==nid;area=float(areas.get(name,np.count_nonzero(region)*dx*dy))
        print(f"Settlement terrain survey: {name} ({area:.1f} mi²)",flush=True)
        for r in rules.get(str(nid),rules.get(nid,[])):
            kind=r["kind"];mode=r["mode"];radius=float(r["footprint_radius_mi"])
            target=min(int(r["max"]),max(int(r["min"]),int(math.floor(area*float(r["per_mi2"])+.5))))
            if not target:continue
            cap=SLOPE_CAP[mode]
            size=r["size_class"]
            if size in ("city","town") and mode not in ("platform","tree","pirate_nw","tharras_coast","tharras_wind","saheer_coast"):
                cap=min(cap,8)
            if mode=="platform":
                eligible=sea&(nation==0)&(platform_dist<=.65)&(z>=-350)&safe
                # Shallow water platform footprint can be engineered; do not
                # demand flat ground beneath it.
                fraction=None
                score=scores["platform"]+noise-.5*risk
            else:
                # Check the entire intended footprint, not one favourable centre.
                # High-resolution subcell peak, not the nicely smoothed average.
                site_safe=safe if nid!=11 else (~core&(risk<=env.refinement["tharras_exposure_limit"])&(risk<env.rules["plume_block_threshold"]))
                eligible=region&land&~water&site_safe&(peak<=cap)
                if mode in ("port","cove","pirate_nw"):eligible &= coast<=.85
                if mode=="tharras_coast":eligible &= coast<=.55
                if mode=="saheer_coast":
                    eligible &= (coast<=env.refinement["saheer_max_coast_mi"]) & (z<=env.refinement["saheer_max_elevation_ft"])
                if mode=="pirate_nw" and region.any():
                    ys,xs=np.where(region);Y,X=np.ogrid[:h,:w]
                    eligible &= (Y<=ys.min()+env.refinement["pirate_northern_fraction"]*(ys.max()-ys.min()))
                    eligible &= (X<=xs.min()+env.refinement["pirate_western_fraction"]*(xs.max()-xs.min()))
                    eligible &= coast<=.35
                ny=max(1,2*math.ceil(radius/dy)+1);nx=max(1,2*math.ceil(radius/dx)+1)
                # Use a land-only gentle footprint fraction. The footprint
                # does not have to be coastal at every cell for ports.
                gentle=region&land&~water&site_safe&(peak<=cap)
                fraction=uniform_filter(gentle.astype(np.float32),size=(ny,nx),mode=("constant","wrap"),cval=0)
                # Ports need access, not an uninterrupted patch the size
                # of the whole city. Farmland needs consistent gentle land.
                minimum=.75 if mode=="farm" else .66 if size in ("city","town") else .60
                if mode in ("cove","port"):minimum=.46
                if mode=="pirate_nw":minimum=.30
                if mode in ("tharras_coast","tharras_wind","saheer_coast"):minimum=.36
                if mode=="tree":minimum=.56
                eligible &= fraction>=minimum
                score=scores["cove" if mode=="pirate_nw" else mode]+.65*fraction+noise-.5*risk
                if mode=="pirate_nw" and region.any():
                    ys,xs=np.where(region);Y,X=np.ogrid[:h,:w]
                    nw=(1-(Y-ys.min())/max(1,ys.max()-ys.min()))*.65+(1-(X-xs.min())/max(1,xs.max()-xs.min()))*.35
                    score=score+.55*nw
            idx=np.flatnonzero(eligible.ravel())
            idx=idx[np.argsort(score.ravel()[idx],kind="stable")[::-1]]
            placed=0
            for k in idx:
                y,x=divmod(int(k),w)
                if occupied[y,x]:continue
                add(nid,kind,size,y,x,radius,float(r["spacing_mi"]),
                    coverage=None if fraction is None else fraction[y,x],cap=cap if mode!="platform" else None)
                sites[-1]["coast_distance_mi"]=round(float(coast[y,x]),3) if mode!="platform" else None
                if nid==11:
                    sites[-1]["smoke_shelter_required"]=bool(risk[y,x]>.20)
                    sites[-1]["terrace_survey_required"]=bool(peak[y,x]>10)
                if nid==13:sites[-1]["coastal_settlement"]=True
                if kind=="pirate_seat":sites[-1]["northern_strait_required"]=True
                placed+=1
                if placed>=target:break
            if placed<target:print(f"  {kind}: {placed}/{target}; no forced sites on steep/exposed land",flush=True)
            summary.append(dict(nation_id=nid,nation=name,kind=kind,target=target,placed=placed,shortfall=target-placed))
            del idx,eligible,score,fraction
    return sites,summary


class Grid(T.Grid):
    """Weighted 8-neighbour graph. Directional sailing costs, hard road grade."""
    def __init__(self,valid,cost,width,height,zones=None,elevation=None,limits=None,wind=None,wind_ref=None):
        self.h,self.w=valid.shape;self.width,self.height=width,height
        self.dx,self.dy=width/self.w,height/self.h
        self.cells=np.flatnonzero(valid.ravel()).astype(np.int32)
        self.id=np.full(valid.size,-1,np.int32);self.id[self.cells]=np.arange(len(self.cells),dtype=np.int32)
        self.id=self.id.reshape(valid.shape)
        y,x=np.divmod(self.cells,self.w);self.y,self.x=y,x
        starts=[];ends=[];weights=[]
        for oy,ox in [(0,1),(1,0),(1,1),(1,-1)]:
            ny=np.minimum(y+oy,self.h-1);nx=(x+ox)%self.w
            good=(y+oy<self.h)&valid[ny,nx]
            if ox and oy:good &= valid[y,nx]&valid[ny,x]
            if zones is not None:
                good &= zones[y,x]==zones[ny,nx]
                if ox and oy:good &= (zones[y,nx]==zones[y,x])&(zones[ny,x]==zones[y,x])
            step=math.hypot(ox*self.dx,oy*self.dy)
            if elevation is not None:
                slope=np.abs(elevation[ny,nx]-elevation[y,x])*100/(step*5280)
                good &= slope<=limits[y,x]
                # No diagonal crossing of a blocked cliff corner: both of
                # the side cells need to be reachable within grade limits.
                if ox and oy:
                    s1=np.abs(elevation[y,nx]-elevation[y,x])*100/(self.dx*5280)
                    s2=np.abs(elevation[ny,x]-elevation[y,x])*100/(self.dy*5280)
                    s3=np.abs(elevation[ny,nx]-elevation[y,nx])*100/(self.dy*5280)
                    s4=np.abs(elevation[ny,nx]-elevation[ny,x])*100/(self.dx*5280)
                    # Either orthogonal alternative must be physically passable.
                    lim=limits[y,x]
                    good &= ((s1<=lim)&(s3<=lim))|((s2<=lim)&(s4<=lim))
            a=np.flatnonzero(good).astype(np.int32);b=self.id[ny[good],nx[good]]
            base=step*(cost[y[good],x[good]]+cost[ny[good],nx[good]])*.5
            if elevation is not None:
                # Strong additional penalty to make valley roads preferable
                # even when steeper segments are physically within limit.
                base*=1+5*(slope[good]/np.maximum(limits[y[good],x[good]],1))**2
            if wind is not None:
                wx,wy=wind
                vx=(wx[y[good],x[good]]+wx[ny[good],nx[good]])*.5
                vy=(wy[y[good],x[good]]+wy[ny[good],nx[good]])*.5
                speed=np.hypot(vx,vy)
                align=(vx*(ox*self.dx)+vy*(oy*self.dy))/(np.maximum(speed,1e-8)*step)
                strength=np.clip(speed/wind_ref,.12,1.8)
                # Approximate polar: beam/broad reach fastest, direct upwind
                # very slow (effective tacking progress), wind speed relative.
                # Not nautical knots; cost remains relative weighted miles.
                def effort(dot):
                    polar=np.interp(dot,[-1,-.85,-.5,0,.5,1],[.13,.25,.62,1.08,1.17,.85])
                    return base/np.maximum(.08,polar*strength)
                ab=effort(align);ba=effort(-align)
            else:ab=ba=base
            starts.extend((a,b));ends.extend((b,a));weights.extend((ab,ba))
        self.graph=coo_matrix((np.concatenate(weights).astype(np.float32),
              (np.concatenate(starts),np.concatenate(ends))),shape=(len(y),len(y))).tocsr()
        _,self.component=connected_components(self.graph,directed=False)
        self.uvs=np.column_stack(((x+.5)/self.w,(y+.5)/self.h))
        self.xy=self.uvs*np.array([width,height])

    def track(self,a,b):
        if self.component[a]!=self.component[b]:return None,None
        if a==b:return [int(a)],0.
        d,p=self.search(a)
        if not np.isfinite(d[b]):return None,None
        return self.unwind(a,b,p),float(d[b])


def land_pass(z,hydro,nation,peak,avg,fine_land,sites,width,height,env,core,risk,issues):
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation<255)&(hydro!=2)&(fine_land>=.75)
    valid=land & ~np.isin(nation,[2,10,12,14]) & ~core & (risk<env.rules["plume_block_threshold"])
    h,w=z.shape;dx,dy=width/w,height/h
    cap_cfg=env.rules["road_max_grade_pct"]
    limits=np.array([float(cap_cfg.get(str(i),cap_cfg["default"])) for i in range(256)],np.float32)[nation]
    # Subcell cliffiness and lateral slope matter even when along-track grade
    # looks gentle. Exclude extreme roughness; retain up to moderate cross
    # slope for contour-following roads.
    valid &= avg<=np.maximum(limits*1.7,12)
    cost=(1+3.5*(avg/np.maximum(limits,1))**2+2.5*(peak/np.maximum(limits,1))**2
          +np.where(hydro==1,24,0)+8*risk)
    grid=Grid(valid,cost,width,height,nation,elevation=z,limits=limits)
    bynation={nid:grid.nodes_at(nation==nid) for nid in range(1,15)}
    groups=defaultdict(list)
    for s in sites:
        nid=s["nation_id"]
        if nid in (2,10,12,14):continue
        idx,delta=grid.nearest(s["uv"],bynation[nid])
        if idx is None or delta>MAX_SITE_SNAP_MI:
            issues.append({"site_id":s["id"],"reason":"no_same_nation_road_cell_near_site"})
            continue
        if delta>.5*math.hypot(grid.dx,grid.dy)+1e-6:
            issues.append({"site_id":s["id"],"reason":"site_access_needs_local_survey","offset_mi":round(delta,3)})
        groups[(nid,int(grid.component[idx]))].append((s,idx))

    roads=[];edge_styles={};crossings={}; NETWORK_ORDER={
        "trade_road":5,"engineered_road":5,"market_road":4,"industrial_track":4,
        "forest_corridor":3,"mining_track":3,"coastal_road":3,
        "basalt_road":3,"ceremonial_path":3,"cove_path":2,"local_path":2,"farm_track":1,"mountain_track":2}
    def add_road(a,b,path,style):
        if not path or len(path)<2:return
        rid=f"road-{len(roads)+1:04d}"
        points=[grid.uv(k) for k in path]
        nodes=np.asarray(path)
        elevations=z[grid.y[nodes],grid.x[nodes]]
        steps=np.array([planar_dist(a,b,width,height) for a,b in zip(points,points[1:])])*5280
        max_grade=float(np.max(np.abs(np.diff(elevations))*100/np.maximum(steps,1e-8)))
        max_subcell=float(np.max(peak[grid.y[nodes],grid.x[nodes]]))
        # Major cart roads steeper than 8% are not silently advertised as
        # full trade roads; they need local grading or a gentler alignment.
        original_style=style
        if style in ("trade_road","engineered_road") and max_grade>8.001:style="mountain_track"
        roads.append(dict(id=rid,from_id=a["id"],to_id=b["id"],nation_id=a["nation_id"],
                          kind=style,points=points,length_mi=path_length(points,width,height),
                          max_grid_grade_pct=round(max_grade,3),max_subcell_grade_pct=round(max_subcell,2),
                          road_grade_limit_pct=round(float(limits[grid.y[nodes[0]],grid.x[nodes[0]]]),2),
                          requested_kind=original_style,
                          needs_grade_survey=bool(max_subcell>max_grade+5 or style=="mountain_track"),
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


def survey_canal(sea,coastal,open_component,z,nation,hydro,fine_block,features,env):
    """Survey the authored corridor. Never mutate the DEM or ocean mask."""
    f=next((f for f in features if f.get("kind")=="canal"),None)
    if not f or len(f.get("points",[]))<2:
        return None,dict(status="unresolved",reason="no_authored_canal_line")
    scale=np.array([sea.width,sea.height])
    p=np.asarray(f["points"],float)*scale
    a0,b0=p[0],p[-1];mid=(a0+b0)/2
    axis=b0-a0;L=float(np.linalg.norm(axis))
    if L<1e-6:return None,dict(status="unresolved",reason="zero_length_authored_line")
    axis/=L;normal=np.array([-axis[1],axis[0]])
    cfg=env.refinement;radius=cfg["canal_search_mi"]
    # Mouths must be on open, safe, coastal water; opposite sides of marker.
    near=sea.nodes_at(coastal<=max(sea.dx,sea.dy)*2.5)
    near=near[sea.component[near]==open_component]
    q=sea.xy[near];relative=q-mid
    along=relative@axis;across=np.abs(relative@normal)
    left=np.flatnonzero((along<-.04)&(np.linalg.norm(q-a0,axis=1)<=radius)&(across<radius*.65))
    right=np.flatnonzero((along>.04)&(np.linalg.norm(q-b0,axis=1)<=radius)&(across<radius*.65))
    left=near[left[np.argsort(np.linalg.norm(q[left]-a0,axis=1))[:55]]]
    right=near[right[np.argsort(np.linalg.norm(q[right]-b0,axis=1))[:55]]]
    h,w=z.shape;step=min(sea.width/w,sea.height/h)*.4
    candidates=[]
    for a in left:
        for b in right:
            pa,pb=sea.xy[a],sea.xy[b];length=float(np.linalg.norm(pb-pa))
            if not .12<length<=cfg["canal_max_length_mi"]:continue
            # Stay aligned with the drawn SW–NE crossing, rather than
            # taking a random shortcut cutting a nearby headland.
            if float(np.dot((pb-pa)/length,axis))<.65:continue
            # Check against every fine planning cell along the segment.
            t=np.linspace(0,1,max(8,math.ceil(length/step)+1))
            pts=(pa+(pb-pa)*t[:,None])/scale
            x=np.clip((pts[:,0]*w).astype(int),0,w-1)
            y=np.clip((pts[:,1]*h).astype(int),0,h-1)
            elev=z[y,x];dry=(elev>0)|fine_block[y,x]|(nation[y,x]>0)
            if not np.isfinite(elev).all() or dry[0] or dry[-1] or not dry.any() or np.any(hydro[y,x]==2):continue
            # No other nation's land; mixed intertidal cells with no ID are
            # allowed only if not positive dry land.
            if np.any(dry & ((nation[y,x]!=8)&((nation[y,x]!=0)|(elev>0)))):continue
            starts=np.flatnonzero(dry & ~np.r_[False,dry[:-1]])
            ends=np.flatnonzero(dry & ~np.r_[dry[1:],False])
            if len(starts)!=1 or not np.any(elev>0):continue
            j,k=int(starts[0]),int(ends[0])
            cut=elev[dry]
            centre=(pa+(pb-pa)*((t[j]+t[k])*.5))
            deviation=float(np.linalg.norm(centre-mid))
            if deviation>radius*.65:continue
            dry_length=length*(t[k]-t[j]+1/(len(t)-1))
            merit=length*.4+dry_length+.003*max(0,float(cut.max()))+.004*float(np.maximum(cut,0).mean())+deviation*.7
            candidates.append((merit,int(a),int(b),length,dry_length,float(cut.max()),pts[[j-1,k+1]].tolist()))
    if not candidates:
        return None,dict(status="unresolved",reason="no_verified_opposite_mouths_and_single_khordall_land_cut",authored_points=f["points"],candidate_mouth_counts=[len(left),len(right)])
    candidates.sort(key=lambda x:x[0])
    # Compute true shortest natural distance on the same safe maritime graph
    # before adding the artificial cut. Wind-weighted routing comes next.
    g=sea.graph.copy()
    rows=np.repeat(np.arange(g.shape[0],dtype=np.int32),np.diff(g.indptr))
    ddx=np.abs(sea.x[rows]-sea.x[g.indices]);ddx=np.minimum(ddx,sea.w-ddx)*sea.dx
    ddy=np.abs(sea.y[rows]-sea.y[g.indices])*sea.dy
    g.data=np.hypot(ddx,ddy).astype(g.data.dtype)
    del rows,ddx,ddy
    # Examine geographically varied pairs (limited number of full graph scans).
    tested=0;seen=set();best=None
    for merit,a,b,length,cut,high,shore in candidates:
        if a in seen:continue
        seen.add(a);tested+=1
        natural=dijkstra(g,directed=True,indices=a)
        # Evaluate all of this start's top geometric alternatives.
        for m,c,d,L2,cut2,high2,shore2 in candidates:
            if c!=a:continue
            detour=float(natural[d])
            if not np.isfinite(detour):continue
            if detour<L2*cfg["canal_min_detour_ratio"] or detour-L2<cfg["canal_min_saving_mi"]:continue
            value=m-.12*min(30,detour-L2)
            if best is None or value<best[0]:
                best=(value,c,d,L2,cut2,high2,shore2,detour)
        if tested>=20:break
    del g
    if best is None:return None,dict(status="unresolved",reason="no_verified_cut_with_meaningful_natural_detour_saving",authored_points=f["points"],cuts_considered=len(candidates))
    _,a,b,L,cut,high,shore,detour=best
    # Explicit provisional two-way tow/lock edge. No other sea edge crosses
    # land. Apply an engineering passage cost, not ordinary sailing wind.
    effort=L*1.5+.12
    edge=coo_matrix((np.array([effort,effort],np.float32),([a,b],[b,a])),shape=sea.graph.shape).tocsr()
    if sea.graph[a,b]!=0 or sea.graph[b,a]!=0:raise ValueError("Canal duplicates ordinary sailing edge")
    sea.graph=(sea.graph+edge).tocsr()
    result=dict(status="proposed_navigable_cut_not_built",authored_points=f["points"],
        points=[sea.uv(a),sea.uv(b)],shoreline_mouth_uv=shore,
        passage_length_mi=round(L,3),estimated_dry_cut_mi=round(cut,3),
        max_cut_elevation_ft=round(high,1),natural_safe_detour_mi=round(detour,3),
        saved_mi=round(detour-L,3),cost_weighted_miles=round(effort,3),
        planning_grid_ft=round(step/.4*5280,1),requires_engineering_survey=True)
    print("Canal: %.2f mi proposed passage versus %.2f mi natural safe detour"%(L,detour),flush=True)
    return (a,b,effort),result


def uses_canal(nodes,canal):
    return bool(canal and any({a,b}=={canal[0],canal[1]} for a,b in zip(nodes,nodes[1:])))


def sea_pass(z,hydro,nation,fine_block,sites,landgrid,groups,add_road,width,height,config,env,issues,features):
    h,w=z.shape;sw=min(SEA_WIDTH,w);sh=max(1,round(h*sw/w))
    # Conservative: if a coarse cell contains a fine land/lake cell, it is
    # excluded. Approaches through very narrow fjords are left for local survey.
    blocked=fine_block|(z>0)|(nation>0)|(hydro==2)|~np.isfinite(z)
    land=resize(blocked.astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
    if Path("world_nation_mask.npy").exists():
        orig=np.load("world_nation_mask.npy",allow_pickle=False)
        land |= resize((orig>0).astype(np.uint8)*255,sw,sh,Image.Resampling.BOX)>0
        del orig
    depth=resize(z.astype(np.float32),sw,sh,Image.Resampling.BILINEAR)
    core,risk=env.fields(sw,sh)
    hazard=env.void_mask(sw,sh)|core|(risk>=env.rules["plume_block_threshold"])
    masks=[dict(kind="void_sea",**env.rules["void_exclusion"])]+[dict(kind="smoke_circle",**v) for v in env.vents]
    valid=~land & ~hazard & np.isfinite(depth)
    coastal=periodic_distance(land,width/sw,height/sh)
    cost=1+.35*np.exp(-coastal/.45)+.25*np.exp(-np.maximum(-depth,0)/60)+9*risk
    sea=Grid(valid,cost,width,height,wind=env.wind_fields(sw,sh),wind_ref=env.wind_ref)
    # Candidate approaches are in open water just off a land cell. Search
    # across the seam with a tiled KD tree. No made-up dock line over land.
    if not len(sea.cells):raise ValueError("No safe sea cells")
    open_component=int(np.argmax(np.bincount(sea.component)))
    open_nodes=np.flatnonzero(sea.component==open_component).astype(np.int32)
    canal,canal_audit=survey_canal(sea,coastal,open_component,z,nation,hydro,fine_block,features,env)
    if not canal:issues.append(dict(reason="canal_survey_unresolved",details=canal_audit))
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
    # The capital has TWO distinct navigable approaches, not a single port
    # on one coast. Preserve the normal harbour too if it is a distinct node.
    canal_gates=[]
    if canal:
        city=next((a for a in sites if a["kind"]=="canal_city"),None)
        if city is not None:
            for side,node in zip(("southwest","northeast"),canal[:2]):
                g=next((a for a in gateways if a["site_id"]==city["id"] and g_nodes[a["id"]]==node),None)
                if g is None:g=gateway(city,node,None,0.)
                g.update(canal_mouth=side,status="proposed_canal_mouth_needs_survey")
                canal_gates.append(g)
            canal_audit["gateway_ids"]=[g["id"] for g in canal_gates]
    # A north-coast seat should not be quietly replaced by a southern one.
    seat=next((s for s in sites if s["kind"]=="pirate_seat"),None)
    if seat and not any(g["site_id"]==seat["id"] for g in gateways):
        issues.append(dict(reason="northern_pirate_seat_has_no_verified_harbour",site_id=seat["id"]))
    bynation=defaultdict(list)
    for g in gateways:bynation[g["nation_id"]].append(g)
    routes=[];links=set()
    def sea_distance(a,b):return planar_dist(a["approach_uv"],b["approach_uv"],width,height)
    def connected(a,b):return sea.component[g_nodes[a["id"]]]==sea.component[g_nodes[b["id"]]]
    def link(a,b,kind,cargo=None,note=None):
        key=tuple(sorted((a["id"],b["id"])))
        if key in links:return
        if kind=="canal_passage":
            nodes=[g_nodes[a["id"]],g_nodes[b["id"]]]
            back=nodes[::-1];effort=back_effort=canal[2]
        else:
            nodes,effort=sea.track(g_nodes[a["id"]],g_nodes[b["id"]])
            back,back_effort=sea.track(g_nodes[b["id"]],g_nodes[a["id"]])
        if nodes is None or back is None:
            issues.append(dict(reason="no_safe_sea_route",from_id=a["id"],to_id=b["id"],kind=kind));return
        if len(nodes)<2:
            issues.append(dict(reason="shared_approach_needs_local_connection",from_id=a["id"],to_id=b["id"]));return
        links.add(key);pts=[sea.uv(n) for n in nodes];ret=[sea.uv(n) for n in back]
        routes.append(dict(id=f"sea-{len(routes)+1:03d}",from_id=a["id"],to_id=b["id"],
          nations=[a["nation_id"],b["nation_id"]],kind=kind,cargo=cargo or [],
          note=note or "",points=pts,length_mi=path_length(pts,width,height),
          return_points=ret,return_length_mi=path_length(ret,width,height),
          outward_weighted_miles=round(effort,3),return_weighted_miles=round(back_effort,3),
          outward_max_smoke_exposure=round(float(np.max(risk[sea.y[nodes],sea.x[nodes]])),3),
          return_max_smoke_exposure=round(float(np.max(risk[sea.y[back],sea.x[back]])),3),
          uses_proposed_canal=uses_canal(nodes,canal),return_uses_proposed_canal=uses_canal(back,canal),
          status="provisional_route_not_navigation_survey"))
    if len(canal_gates)==2:
        link(*canal_gates,"canal_passage",note="Proposed navigable passage; not yet physically excavated")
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
            dist,_=sea.search(g_nodes[a["id"]])
            back_dist,_=sea.search(g_nodes[b["id"]])
            d=float(dist[g_nodes[b["id"]]]+back_dist[g_nodes[a["id"]]])
            if best is None or d<best[0]:best=(d,a,b)
        if best:link(best[1],best[2],kind,req.get("cargo"),req.get("note"))
    canal_audit["other_shipping_links_using_canal"]=sum(r["kind"]!="canal_passage" and (r["uses_proposed_canal"] or r["return_uses_proposed_canal"]) for r in routes)
    return gateways,routes,masks,land,hazard,risk,sea,canal_audit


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
        a,b=next(iter(remaining));remaining.remove((a,b));style=styles[a,b]
        path=extend([a,b],style);path=extend(path[::-1],style)
        out.append(dict(kind=style,points=[grid.uv(n) for n in path]))
    return out



def render_geography(z,nation,peak,nations,sites,roads,gateways,routes,env,width,height,features):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    h,w=z.shape;aspect=height/width
    # Shaded relief from the actual DEM (display copy only).
    pw=min(2048,w);ph=round(h*pw/w)
    zz=resize(np.nan_to_num(z,nan=-10000).astype(np.float32),pw,ph,Image.Resampling.BILINEAR)
    nn=resize(nation,pw,ph,Image.Resampling.NEAREST)
    slope=resize(peak.astype(np.float32),pw,ph,Image.Resampling.BILINEAR)
    land=zz>0;palette=np.tile(to_rgb("#9b9b8b"),(256,1)).astype(np.float32)
    for n in nations:palette[int(n["id"])]=to_rgb(n["colour"])
    weight=gaussian_filter(land.astype(np.float32),1,mode=("nearest","wrap"))
    smooth=gaussian_filter(np.where(land,zz,0).astype(np.float32),1,mode=("nearest","wrap"))/np.maximum(weight,1e-6)
    gy=np.gradient(smooth,axis=0)/(height/ph*5280)
    gx=(np.roll(smooth,-1,axis=1)-np.roll(smooth,1,axis=1))/(2*width/pw*5280)
    # Visible hillshade and elevation tint are for inspection, not routing.
    shade=np.clip((.76+.43*gx+.56*gy)/np.sqrt(1+gx*gx+gy*gy),.17,1.15)
    depth=np.clip(-zz/2500,0,1)
    ocean=np.array([.16,.31,.37])[None,None,:]*(.95-.40*depth[:,:,None])
    tint=palette[nn]*(.73+.26*np.clip(zz/1800,0,1)[:,:,None])
    # Boost terrain relief on display so the user can visually verify terrain.
    relief=np.clip(tint*shade[:,:,None]+.06,0,1)
    base=np.where(land[:,:,None],relief,ocean)
    core,risk=env.fields(pw,ph)
    void=env.void_mask(pw,ph)&~land
    smoke=np.zeros((ph,pw,4),np.float32);smoke[:,:,:3]=[.64,.23,.49]
    smoke[:,:,3]=np.maximum(.72*risk,.22*void)
    smoke[core,:3]=[.87,.23,.22];smoke[core,3]=.65
    road_col={"trade_road":("#fff0b0",1.5),"engineered_road":("#ffd69f",1.4),
       "market_road":("#f3cf8c",1.0),"farm_track":("#d9c5a0",.65),
       "forest_corridor":("#e0f3c8",.85),"mountain_track":("#ffa46b",1.0),
       "mining_track":("#d4d4c6",.85)}
    sea_col={"protected_trade":("#ffcc7c",1.65),"trade":("#89eff5",1.2),
       "restricted":("#d6a6eb",1.2),"pilgrimage":("#dbbaff",1.05),"canal_passage":("#ff80d1",2.4)}
    def split(points):
        out=[];cur=[]
        for u,v in points:
            y=v*aspect
            if cur and abs(cur[-1][0]-u)>.5:
                pu,pv=cur[-1];uu=u+(1 if pu>u else -1);border=1 if pu>u else 0
                yy=pv+(y-pv)*(border-pu)/(uu-pu)
                out.append(cur+[(border,yy)]);cur=[(1-border,yy)]
            cur.append((u,y))
        if len(cur)>1:out.append(cur)
        return out
    def collection(ax,rows,styles,default,zorder,key="points",dashed=False,alpha=.9):
        groups=defaultdict(list)
        for r in rows:groups[r["kind"]].extend(split(r[key]))
        for k,lines in groups.items():
            col,lw=styles.get(k,default)
            ax.add_collection(LineCollection(lines,colors=col,linewidths=lw*(.65 if dashed else 1),
                zorder=zorder,alpha=alpha,linestyles="dashed" if dashed else "solid"))
    wind_u,wind_v=np.meshgrid(np.linspace(.025,.975,24),np.linspace(.035,.965,18))
    a,b=env.sample(wind_u,wind_v);strength=np.hypot(a,b)
    # Arrows in actual map coordinates (y grows down), direction from wind map.
    fac=.028*np.clip(strength/env.wind_ref,.2,1.4)/np.maximum(strength,1e-8)
    wind_on_land=nn[(wind_v*ph).astype(int),(wind_u*pw).astype(int)]>0
    def draw(filename,title,limits=None,show_routes=True,show_sea=True,show_steep=False):
        fig,ax=plt.subplots(figsize=(17,11),facecolor="#20282b")
        ax.imshow(base,extent=[0,1,aspect,0],interpolation="nearest")
        # Real elevation contours, subdued so the roads remain legible.
        small=zz[::2,::2];yy=np.linspace(0,aspect,small.shape[0]);xx=np.linspace(0,1,small.shape[1])
        levels=[l for l in (250,500,1000,1500,2000,3000,4000) if l<np.nanmax(small)]
        if levels:
            ax.contour(xx,yy,np.ma.masked_where(small<=0,small),levels=levels,
                colors="#171b1a",linewidths=.35,alpha=.34,zorder=1)
        if show_steep:
            rgba=np.zeros((ph,pw,4),np.float32);rgba[:,:,:3]=[.72,.19,.10]
            rgba[:,:,3]=np.where(land,.55*np.clip((slope-10)/20,0,1),0)
            ax.imshow(rgba,extent=[0,1,aspect,0],interpolation="nearest",zorder=1.5)
        ax.imshow(smoke,extent=[0,1,aspect,0],interpolation="nearest",zorder=2)
        # Boundaries of moderate and high modelled exposure distinguish plume
        # avoidance from the solid red permanent cores.
        risk_small=risk[::2,::2]
        ax.contour(np.linspace(0,1,risk_small.shape[1]),np.linspace(0,aspect,risk_small.shape[0]),
            risk_small,levels=[.3,env.rules["plume_block_threshold"]] if env.rules["plume_block_threshold"]>.3 else [env.rules["plume_block_threshold"]],
            colors="#e2a8ca",linewidths=.55,linestyles="dashed",alpha=.6,zorder=2.2)
        if show_sea:
            mask=~wind_on_land
            ax.quiver(wind_u[mask],wind_v[mask]*aspect,(a*fac)[mask],(b*fac)[mask],
                  angles="xy",scale_units="xy",scale=1,color="#d4e6e5",alpha=.36,
                  width=.0011,headwidth=3.5,zorder=2.4)
            if show_routes:
                collection(ax,routes,sea_col,("#76b9c4",.7),3,key="return_points",dashed=True,alpha=.6)
                collection(ax,routes,sea_col,("#76b9c4",.7),3.1)
        if show_routes:collection(ax,roads,road_col,("#ddd1b6",.8),4)
        for s in sites:
            u,v=s["uv"];r=rank(s)
            colour="#ffd0c2" if s["manual"] and not s["location_matches_planning_mask"] else "#fff2cb"
            ax.scatter(u,v*aspect,s=32 if r>=5 else 13 if r>=4 else 6 if r>=3 else 2.5,
                marker="D" if s["manual"] else "o",c=colour,linewidths=0,zorder=5)
            if s["manual"] or s["kind"] in ("pirate_seat","foreign_port","platform_hub","pilgrimage_complex","hidden_capital"):
                if limits and not (limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):continue
                ax.annotate(s["name"] if s["manual"] else s["kind"].replace("_"," ").title(),
                    (u,v*aspect),xytext=(4,4),textcoords="offset points",color="white",fontsize=7,zorder=7)
        if show_routes and show_sea:
            for g in gateways:
                u,v=g["approach_uv"];ax.scatter(u,v*aspect,s=12,marker="^",c="#b1efff",linewidths=0,zorder=5)
        for i,c in enumerate(env.vents,1):
            u,v=c["uv"]
            if limits and not(limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):continue
            ax.scatter(u,v*aspect,s=28,marker="X",c="#ffb0a1",linewidths=0,zorder=6)
            ax.annotate(c["name"].replace("Smoke Circle","Circle"),(u,v*aspect),xytext=(4,-9),textcoords="offset points",color="#ffcfbd",fontsize=7,zorder=6)
        for f in features:
            if f["kind"]=="canal" and "points" in f:
                p=np.asarray(f["points"]);verified=f.get("status")=="proposed_navigable_cut_not_built"
                ax.plot(p[:,0],p[:,1]*aspect,c="#ff80d1",ls="--",lw=2.5,zorder=8)
                if verified:
                    ax.scatter(p[[0,-1],0],p[[0,-1],1]*aspect,c="#ff80d1",marker="s",s=30,zorder=9)
                    if limits:
                        for j,name in [(0,"SW entrance"),(-1,"NE entrance")]:
                            ax.annotate(name,(p[j,0],p[j,1]*aspect),xytext=(4,7),textcoords="offset points",color="white",fontsize=8,zorder=9)
        ax.set_xlim(limits[:2] if limits else (0,1))
        ax.set_ylim((limits[3],limits[2]) if limits else (aspect,0))
        ax.set_aspect("equal");ax.axis("off")
        ax.set_title(title,color="white")
        keys=[("#ffe1a0","Major roads","-"),("#d9c5a0","Minor roads","-"),("#ffa46b","Steep track / survey","-"),
              ("#89eff5","Trade / outward","-"),("#89eff5","Return sailing","--"),("#ffcc7c","Protected trade","-"),
              ("#e36a62","Smoke cores","-"),("#79516f","Plume / Void Sea","-"),("#ff80d1","Proposed canal","--")]
        if not show_sea:keys=[k for k in keys if k[1] not in ("Trade / outward","Return sailing","Protected trade")]
        if show_steep:keys.append(("#ba5832","Steep terrain (10–30%+)","-"))
        if not show_routes:keys=[k for k in keys if k[1] in ("Smoke cores","Plume / Void Sea","Proposed canal")]
        ax.legend(handles=[Line2D([0],[0],color=c,lw=2,ls=ls,label=n) for c,n,ls in keys],
                  loc="upper center",bbox_to_anchor=(.5,-.02),ncol=5,fontsize=8)
        fig.savefig(filename,dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)
    draw("preview_settlements_terrain_v4.png","Pagurath — settlement terrain survey",show_routes=False)
    draw("preview_transport_world_v3.png","Pagurath — relief, smoke and prevailing wind")
    yy,xx=np.where(nation==8)
    if len(xx):
        limits=(max(0,xx.min()/w-.02),min(1,(xx.max()+1)/w+.02),
                max(0,yy.min()/h*aspect-.02),min(aspect,(yy.max()+1)/h*aspect+.02))
        draw("preview_transport_khordall_v3.png","Khordall — slope-screened roads and settlements",limits,show_sea=False,show_steep=True)
    for f in features:
        if f.get("kind")!="canal" or not f.get("points"):continue
        p=np.asarray(f["points"]);a,b=np.mean(p,axis=0)
        margin=max(.022,float(np.ptp(p[:,0]))*.7,float(np.ptp(p[:,1]))*aspect*.7)
        limits=(a-margin,a+margin,b*aspect-margin,b*aspect+margin)
        draw("preview_khordall_canal_v3.png","Khordall — "+("proposed navigable canal survey" if f.get("status")=="proposed_navigable_cut_not_built" else "canal entrance unresolved"),limits,show_steep=True)
    yy,xx=np.where(nation==11)
    if len(xx):
        limits=(max(0,xx.min()/w-.025),min(1,(xx.max()+1)/w+.075),
                max(0,yy.min()/h*aspect-.035),min(aspect,(yy.max()+1)/h*aspect+.015))
        draw("preview_tharras_v3.png","Tharras — exposed coasts, sheltered terraces and smoke drift",limits)


def run(work_width):
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=load_terrain(work_width)
    if not Path(RULE_FILE).exists():
        defaults=dict(DEFAULT)
        if Path("world_transport_rules.json").exists():
            defaults["void_exclusion"]=read("world_transport_rules.json").get("void_exclusion",DEFAULT["void_exclusion"])
        write(RULE_FILE,defaults)
    cfg=read(RULE_FILE)
    if not Path(REFINEMENT_FILE).exists():write(REFINEMENT_FILE,REFINEMENTS)
    cfg["refinements"]={**REFINEMENTS,**read(REFINEMENT_FILE)}
    env=Environment(width,height,cfg,meta)
    original=read("world_settlement_rules.json")["rules"] if Path("world_settlement_rules.json").exists() else C.RULES
    sr={str(k):[dict(r) for r in rows] for k,rows in original.items()}
    # Target 60+ dispersed places rather than a handful of big flat cities.
    sr["11"]=[
        C.rule("wind_trade_port",.10,6,10,.80,.12,"tharras_coast","town"),
        C.rule("fishing_village",.34,24,34,.38,.055,"tharras_coast","village"),
        C.rule("terrace_hamlet",.28,18,28,.40,.045,"tharras_wind","village"),
        C.rule("wind_workshop",.14,9,16,.44,.04,"tharras_wind","outpost")]
    sr["13"]=[dict(r,mode="saheer_coast",footprint_radius_mi=min(r["footprint_radius_mi"],.09)) for r in sr["13"]]
    sr["9"]=[dict(r,footprint_radius_mi=.12) if r["kind"]=="pirate_seat" else r for r in sr["9"]]
    # Enforce seat first, before other settlements claim the northern shores.
    sr["9"].sort(key=lambda r:r["kind"]!="pirate_seat")
    # Export revised effective rules, leaving the original editable file intact.
    if Path("world_settlement_rules_v4.json").exists():
        sr=read("world_settlement_rules_v4.json")["rules"]
    else:
        write("world_settlement_rules_v4.json",dict(version=4,rules=sr))
    landmarks=read("world_landmarks_proposed.json")
    transport=read("world_transport_rules.json") if Path("world_transport_rules.json").exists() else T.DEFAULT
    h,w=z.shape;core,risk=env.fields(w,h)
    sites,counts=plan_settlements(z,hydro,nation,peak,avg,fine_land,nations,width,height,sr,landmarks,
                                 meta.get("land_area_mi2",{}),env,core,risk)
    def site_audit(old):
        # Both prior and new site grades measured at the SAME new DEM survey.
        vals=[];sampled=0
        for s in old:
            if s.get("manual") or s["nation_id"]==10:continue
            u,v=s["uv"];x=min(w-1,int(u*w));y=min(h-1,int(v*h))
            if z[y,x]>0 and np.isfinite(z[y,x]):
                vals.append(float(peak[y,x]));sampled+=1
        return dict(sampled=sampled,median_peak_pct=round(float(np.median(vals)),2) if vals else None,
            p90_peak_pct=round(float(np.percentile(vals,90)),2) if vals else None)
    old=read("world_civilisation_plan_v2.json")["settlements"] if Path("world_civilisation_plan_v2.json").exists() else []
    comparison=dict(previous=site_audit(old),new=site_audit(sites))
    plan=dict(version=4,coordinate_space="raster_uv",world_width_mi=width,world_height_mi=height,
        planning_width=w,planning_height=h,settlements=sites,terrain_features=landmarks.get("terrain_features",[]),
        roads=[],shipping_routes=[],status="terrain_and_smoke_screened_settlement_preview",smoke_zones_applied=True)
    write("world_civilisation_plan_v4.json",plan)
    write("world_settlement_summary_v4.json",dict(total_sites=len(sites),rules=counts,
          shortfall=sum(q["shortfall"] for q in counts),slope_comparison=comparison))
    print("Routing land transport with hard directional grades...",flush=True)
    issues=[]
    grid,groups,roads,styles,crossings,add_road,order=land_pass(z,hydro,nation,peak,avg,fine_land,sites,width,height,env,core,risk,issues)
    gateways,routes,masks,sea_land,sea_hazard,sea_risk,sea,canal_audit=sea_pass(z,hydro,nation,fine_block,sites,grid,groups,add_road,width,height,transport,env,issues,plan["terrain_features"])
    for f in plan["terrain_features"]:
        if f.get("kind")=="canal":f.update(canal_audit)
    # Flag land corridors crossing the future cut. They are not automatically
    # treated as bridges or deleted from the current terrain.
    if "points" in canal_audit:
        a,b=np.array(canal_audit["points"])*[width,height]
        d=b-a
        def cross(v,w):return v[...,0]*w[...,1]-v[...,1]*w[...,0]
        for road in roads:
            pts=np.array(road["points"])*[width,height]
            u=pts[:-1];v=pts[1:];e=v-u;den=cross(e,d)
            ok=np.abs(den)>1e-9
            t=np.divide(cross(a-u,d),den,out=np.zeros_like(den),where=ok)
            q=np.divide(cross(a-u,e),den,out=np.zeros_like(den),where=ok)
            hits=np.flatnonzero(ok&(t>=0)&(t<=1)&(q>=0)&(q<=1))
            if len(hits):
                k=int(hits[0]);road["future_canal_crossing_needs_bridge"]=True
                issues.append(dict(reason="future_canal_road_crossing_needs_bridge",road_id=road["id"],uv=((u[k]+t[k]*e[k])/[width,height]).tolist()))
    write("world_civilisation_plan_v4.json",plan)
    write("world_canal_survey_v3.json",canal_audit)
    # Compact wind field for inspection/future integration, in scene UV units.
    # Do not replace the original JavaScript input automatically.
    nh,nw=env.wx.shape
    uu,vv=np.meshgrid(np.linspace(0,1,nw),np.linspace(0,1,nh))
    if env.scene_wind:
        ru=(uu-env.xoff)/env.nw;rv=(vv-env.yoff)/env.nh
        a,b=env.sample(ru,rv)
        a*=env.nw/width;b*=env.nh/height
        outside=(rv<0)|(rv>1)
        a=np.where(outside,env.wx*env.nw/width,a)
        b=np.where(outside,env.wy*env.nh/height,b)
    else:
        a,b=env.sample(uu,vv);a/=width;b/=height
    write("wind_field_planning_v3.json",dict(coordinate_space=cfg["wind_coordinate_space"],vx=a.tolist(),vy=b.tolist(),status="planning_override_not_live_atlas"))

    print("Combining overlapping road edges...",flush=True)
    segments=merge_edges(grid,styles)
    bridges=[dict(uv=grid.uv(n),road_ids=sorted(set(ids)),status="potential_river_crossing_needs_survey") for n,ids in crossings.items()]
    result=dict(version=3,canal_survey=canal_audit,coordinate_space="raster_uv",world_width_mi=width,world_height_mi=height,
        status="terrain_and_wind_transport_preview_only",settlements=sites,terrain_features=plan["terrain_features"],
        roads=roads,road_segments=segments,gateways=gateways,shipping_routes=routes,bridge_candidates=bridges,
        exclusions=masks,smoke_plumes=env.plumes,issues=issues,wind_applied=True,smoke_zones_applied=True,
        wind_units="relative scene vector motion, not knots",route_cost_units="relative weighted miles, not travel time",
        needs_survey=["canal entrances and cutting","local road alignment and river crossings",
                      "harbour approaches","forest elevated walkways","Nori platforms","smoke extent and seasonal conditions"])
    write("world_transport_plan_v3.json",result)
    write("world_transport_summary_v3.json",dict(settlements=len(sites),roads=len(roads),unique_road_segments=len(segments),
        gateways=len(gateways),shipping_routes=len(routes),potential_river_crossings=len(bridges),issue_count=len(issues),
        max_road_grade_pct=max([r["max_grid_grade_pct"] for r in roads],default=0),
        smoke_centres=env.vents,canal_survey=canal_audit,site_slope_comparison=comparison,issues=issues,
        tharras=dict(target=sum(r["target"] for r in counts if r["nation_id"]==11),
                     placed=sum(r["placed"] for r in counts if r["nation_id"]==11)),
        pirate_seat=next((s for s in sites if s["kind"]=="pirate_seat"),None),
        deadlands_capital=next((s for s in sites if s["kind"]=="hidden_capital"),None),
        saheer_sites=[s for s in sites if s["nation_id"]==13]))
    # Release graph and fine masks before drawing the large previews.
    del grid,groups,styles,crossings,add_road,sea,sea_land,sea_hazard,sea_risk
    print("Drawing actual shaded relief and transport previews...",flush=True)
    render_geography(z,nation,peak,nations,sites,segments,gateways,routes,env,width,height,plan["terrain_features"])
    print(f"Done: {len(sites)} sites, {len(roads)} road corridors, {len(routes)} round-trip shipping links, {len(issues)} survey flags.",flush=True)
    print("Old plans, terrain assets and Foundry files were not overwritten.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width",type=int,default=2560,choices=[1536,2048,2560,3072],
                        help="Planning grid width; slope samples at twice this width")
    args=parser.parse_args()
    run(args.width)
