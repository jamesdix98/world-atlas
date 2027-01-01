"""Pagurath coastal settlement refinement: Pirate Seat customs, close southern bypass, verified dry-land settlements.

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
REFINEMENT_FILE="world_coastal_trade_refinements_v6.json"
REFINEMENTS={
    "pirate_northern_fraction":0.30, "pirate_western_fraction":0.70,
    "saheer_max_coast_mi":0.45, "saheer_max_elevation_ft":450,
    "tharras_exposure_limit":0.46,
    "tharras_wind_target_uv":[0.635,0.355],
    "tharras_wind_halfwidth_mi":5.0,
    "canal_search_mi":2.6, "canal_max_length_mi":4.0,
    "canal_min_detour_ratio":1.6, "canal_min_saving_mi":1.0,
    "canal_max_axis_offset_mi":.50, "canal_local_seed_radius_mi":.75,
    "pirate_main_cluster_bbox_uv":[.275,.608,.298,.624],
    "pirate_seat_target_uv":[.288,.616],
    "pirate_min_island_area_mi2":.12, "pirate_brythos_buffer_mi":.35,
    "canal_west_bay_tip_uv":[.1768,.6622],
    "canal_east_bay_tip_uv":[.1825,.6588],
    "canal_bay_window_uv":[.155,.642,.205,.680],
    "canal_bay_snap_mi":.85, "canal_tip_search_mi":1.35,
    "road_secondary_links_per_site":2, "road_secondary_radius_mi":6.,
    "road_secondary_max_detour":5., "road_secondary_min_new_fraction":.30,
    "road_extra_track_grade_pct":4.,
    "canal_smooth_tolerance_mi":.16,
    "close_southern_strait":True,
    "southern_strait_end_v":.84,
    "customs_khordall_partner_nations":[7,9,11,13],
    "coastal_min_setback_mi":.045, "coastal_max_setback_mi":.50,
    "coastal_min_road_area_mi2":.12, "inland_min_setback_mi":.16,
    "coastal_max_move_mi":4.5, "coastal_seat_max_move_mi":.65,
    "coastal_max_feeder_sites_per_nation":16, "coastal_feeder_min_area_mi2":.12,
    "northern_smoke_scenarios":{"prevailing":None,"towards_tharras":[.635,.355],
       "towards_saheer":[.696,.155],"towards_terras":[.845,.266],
       "split_north_east":[[.696,.155],[.845,.266]]}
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
        scenario=self.refinement.get("weather_target_uv")
        for v in self.vents:
            if scenario is None:continue
            distances=[planar_dist(v["uv"],[(q["uv"][0]-self.xoff)/self.nw,(q["uv"][1]-self.yoff)/self.nh],width,height) for q in VENTS[2:4]]
            j=int(np.argmin(distances))
            if min(distances)>1.0 and v["name"] not in ("Smoke Circle 3","Smoke Circle 4"):continue
            # A mixed scenario may give each circle its own downwind target.
            target=np.asarray(scenario,float)
            if target.ndim==2:target=target[j]
            start=np.array(v["uv"],float)
            delta=(target-start)*[width,height]
            length=float(np.linalg.norm(delta))
            if length<1e-6:continue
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

class WeatherEnsemble:
    """Alternative conditions. Equal design scenarios, NOT probabilities."""
    def __init__(self,width,height,rules,meta):
        import copy
        self.rules=rules;self.refinement=rules["refinements"]
        self.width=width;self.height=height
        targets=self.refinement["northern_smoke_scenarios"]
        self.states={}
        for name,target in targets.items():
            cfg=copy.deepcopy(rules);cfg["refinements"]["weather_target_uv"]=target
            self.states[name]=Environment(width,height,cfg,meta)
        self.base=self.states["prevailing"]
        self.vents=self.base.vents;self.plumes=self.base.plumes
        self.wind_ref=self.base.wind_ref
        self.sample=self.base.sample;self.wind_fields=self.base.wind_fields
        self.void_mask=self.base.void_mask
        self.wx=self.base.wx;self.wy=self.base.wy
        self.scene_wind=self.base.scene_wind
        self.xoff=self.base.xoff;self.yoff=self.base.yoff
        self.nw=self.base.nw;self.nh=self.base.nh
        self._sea_risks={}
    def fields(self,w,h):
        # Exposure penalty reflects an ensemble of plausible weather states.
        # High risk in any single state is reported as a weather closure rather
        # than treating every plume as permanent exclusion.
        core=None;total=None;maximum=None
        for e in self.states.values():
            c,r=e.fields(w,h)
            if core is None:core=c.copy();total=r.copy();maximum=r.copy()
            else:core|=c;total+=r;np.maximum(maximum,r,out=maximum)
        return core,(.55*total/len(self.states)+.45*maximum).astype(np.float32)
    def sea_risks(self,w,h):
        if (w,h) not in self._sea_risks:
            self._sea_risks[(w,h)]={name:e.fields(w,h)[1] for name,e in self.states.items()}
        return self._sea_risks[(w,h)]


def relocate_pirate_seat(sites,z,hydro,nation,peak,avg,fine_land,env,core,risk,width,height):
    """Move only the seat, not the political border or other settlements."""
    h,w=z.shape;dx=width/w;dy=height/h
    old=next((s for s in sites if s["kind"]=="pirate_seat"),None)
    remaining=[s for s in sites if s["kind"]!="pirate_seat"]
    cfg=env.refinement
    land=(nation==9)&(z>0)&np.isfinite(z)&(fine_land>=.75)&(hydro!=2)
    labs,num=label(land);areas=np.bincount(labs.ravel())*dx*dy
    areas[0]=0
    coastal=periodic_distance((z<=0)&(fine_land==0),dx,dy)
    foreign=periodic_distance(nation==7,dx,dy)
    yy,xx=np.ogrid[:h,:w];u=(xx+.5)/w;v=(yy+.5)/h
    x0,y0,x1,y1=cfg["pirate_main_cluster_bbox_uv"]
    au,av=cfg["pirate_seat_target_uv"]
    candidate=land&(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)&(areas[labs]>=cfg["pirate_min_island_area_mi2"])
    candidate &= (coastal<=.45)&(foreign>=cfg["pirate_brythos_buffer_mi"])&~core&(risk<env.rules["settlement_exposure_limit"])&(hydro==0)
    gentle=land&(peak<=20)&(hydro==0)
    fraction=uniform_filter(gentle.astype(np.float32),size=(max(3,2*math.ceil(.10/dy)+1),max(3,2*math.ceil(.10/dx)+1)),mode=("constant","wrap"))
    # The authored island is mandatory; a terrace can be surveyed if its
    # natural terrain is steep. No fallback to the eastern or imperial island.
    gap_ok=np.ones(land.shape,bool)
    for s in remaining:
        if s["nation_id"]!=9:continue
        a,b=s["uv"];gap=max(.18,float(s.get("footprint_radius_mi",.08))+.10)
        gap_ok &= (((u-a)*width)**2+((v-b)*height)**2>=gap**2)
    # Native political mask check rather than relying on downsampled labels.
    native=np.load("world_nation_mask.npy",allow_pickle=False)
    X=np.minimum(native.shape[1]-1,(u*native.shape[1]).astype(int))
    Y=np.minimum(native.shape[0]-1,(v*native.shape[0]).astype(int))
    candidate &= native[Y,X]==9
    score=-2*np.hypot((u-au)*width,(v-av)*height)+.7*fraction+.5*np.exp(-peak/15)+.3*np.exp(-((coastal-.15)/.25)**2)-risk
    # Prefer a usable flat footprint without abandoning the requested island.
    ids=np.flatnonzero(candidate&gap_ok&(peak<=25)&(avg<=18))
    if not len(ids):ids=np.flatnonzero(candidate&gap_ok)
    if not len(ids):ids=np.flatnonzero(candidate)
    audit={"status":"unresolved_no_valid_candidate","target_uv":[au,av],"bounds_uv":[x0,y0,x1,y1],"old_uv":old["uv"] if old else None}
    if not len(ids):
        print("PIRATE SEAT UNRESOLVED: no suitable native J'Harras cell on requested western island",flush=True)
        return remaining,audit
    k=int(ids[np.argmax(score.ravel()[ids])]);y,x=divmod(k,w)
    uv=[round((x+.5)/w,7),round((y+.5)/h,7)]
    rec=dict(old or {},id=f"n9-pirate_seat-{x}-{y}",name="J'Harras — Pirate Seat",nation_id=9,nation="J'Harras",kind="pirate_seat",size_class="capital",
        uv=uv,manual=False,footprint_radius_mi=.12,location_matches_planning_mask=True,
        status="western_strait_island_survey",restricted=False,offshore=False,needs_local_survey=True,
        elevation_ft=round(float(z[y,x]),1),grade_pct=round(float(avg[y,x]),2),peak_subcell_grade_pct=round(float(peak[y,x]),2),
        max_site_grade_rule_pct=20,suitable_footprint_fraction=round(float(fraction[y,x]),3),smoke_exposure=round(float(risk[y,x]),3),
        coast_distance_mi=round(float(coastal[y,x]),3),northern_strait_required=True)
    audit.update(status="verified_native_nation_9",new_uv=uv,native_nation_id=9,
        component_area_mi2=round(float(areas[labs[y,x]]),3),brythos_distance_mi=round(float(foreign[y,x]),3),
        coast_distance_mi=rec["coast_distance_mi"],candidate_count=len(ids),
        western_island_requested=True, terrace_survey_required=bool(peak[y,x]>20 or avg[y,x]>15))
    # If the selected spot overlaps an existing minor site, flag it for review.
    collisions=[a for a in remaining if a["nation_id"]==9 and planar_dist(a["uv"],uv,width,height)<.15 and not a.get("manual")]
    if collisions:
        audit["nearby_existing_site_ids"]=[a["id"] for a in collisions]
    rec["territory_audit"]=audit
    print("PIRATE SEAT:",audit,flush=True)
    # Put it before other harbour candidates on the component.
    return [rec]+remaining,audit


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


class RoadGrid(T.Grid):
    """16 directions, same-nation land, grade measured along the road.

    Cross-slope affects the cost and requires benching survey, but is not
    mistaken for longitudinal grade. Extra directions permit gentler
    contour-following where the eight compass directions are too restrictive.
    """
    def __init__(self,valid,cost,width,height,zones,z,preferred,hard):
        self.h,self.w=valid.shape;self.width,self.height=width,height
        self.dx,self.dy=width/self.w,height/self.h
        self.cells=np.flatnonzero(valid.ravel()).astype(np.int32)
        self.id=np.full(valid.size,-1,np.int32);self.id[self.cells]=np.arange(len(self.cells),dtype=np.int32)
        self.id=self.id.reshape(valid.shape)
        y,x=np.divmod(self.cells,self.w);self.y,self.x=y,x
        starts=[];ends=[];weights=[];grades=[]
        directions=[(0,1),(1,0),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1)]
        for oy,ox in directions:
            ny=np.minimum(y+oy,self.h-1);nx=(x+ox)%self.w
            good=(y+oy<self.h)&valid[ny,nx]&(zones[y,x]==zones[ny,nx])
            # Reject paths cutting corners across water, a national boundary
            # or a permanent hazard. Check every traversed cell for knights.
            if oy and ox:
                touched=([(0,ox),(oy,0)] if abs(ox)==oy==1 else
                         ([(0,ox//2 if ox>0 else -1),(1,ox//2 if ox>0 else -1)] if abs(ox)==2 else [(1,0),(1,ox)]))
                for ty,tx in touched:
                    iy=np.minimum(y+ty,self.h-1);ix=(x+tx)%self.w
                    good &= valid[iy,ix]&(zones[iy,ix]==zones[y,x])
            # Calculate along-segment grade at quarter intervals, using
            # bilinear interpolation so a two-cell connection cannot silently
            # jump over a rise. This is still regional DEM, not civil survey.
            step=math.hypot(ox*self.dx,oy*self.dy)
            a=np.flatnonzero(good).astype(np.int32)
            if not len(a):continue
            ay=y[a];ax=x[a];by=ny[a];bx=nx[a]
            prev=z[ay,ax];grade=np.zeros(len(a),np.float32)
            for t in (.25,.50,.75,1.):
                fy=oy*t;fx=ox*t;iy=int(math.floor(fy));ix=int(math.floor(fx))
                sy=fy-iy;sx=fx-ix
                y0=np.minimum(ay+iy,self.h-1);y1=np.minimum(y0+1,self.h-1)
                x0=(ax+ix)%self.w;x1=(x0+1)%self.w
                # At exact cell centres avoid contamination by zero-weight neighbours.
                if sx==0 and sy==0:cur=z[y0,x0]
                elif sx==0:cur=(1-sy)*z[y0,x0]+sy*z[y1,x0]
                elif sy==0:cur=(1-sx)*z[y0,x0]+sx*z[y0,x1]
                else:cur=(1-sy)*((1-sx)*z[y0,x0]+sx*z[y0,x1])+sy*((1-sx)*z[y1,x0]+sx*z[y1,x1])
                grade=np.maximum(grade,np.abs(cur-prev)*100/(step*5280*.25));prev=cur
            keep=np.isfinite(grade)&(grade<=hard[ay,ax]+1e-5)
            a=a[keep];grade=grade[keep];ay=ay[keep];ax=ax[keep];by=by[keep];bx=bx[keep]
            b=self.id[by,bx]
            lim=preferred[ay,ax]
            # A steep shortcut is much more expensive than a long, winding
            # moderate road. Above preferred grade is a signed mountain track.
            extra=np.maximum(0,(grade-lim)/np.maximum(lim,1))
            weight=step*(cost[ay,ax]+cost[by,bx])*.5*(1+5*(grade/np.maximum(lim,1))**2+100*extra+180*extra**2)
            starts.extend((a,b));ends.extend((b,a));weights.extend((weight,weight));grades.extend((grade,grade))
        n=len(y)
        a=np.concatenate(starts) if starts else np.empty(0,np.int32)
        b=np.concatenate(ends) if ends else np.empty(0,np.int32)
        weight=np.concatenate(weights).astype(np.float32) if weights else np.empty(0,np.float32)
        grade=np.concatenate(grades).astype(np.float32) if grades else np.empty(0,np.float32)
        self.graph=coo_matrix((weight,(a,b)),shape=(n,n)).tocsr()
        self.grade_graph=coo_matrix((grade,(a,b)),shape=(n,n)).tocsr()
        _,self.component=connected_components(self.graph,directed=False)
        self.uvs=np.column_stack(((x+.5)/self.w,(y+.5)/self.h));self.xy=self.uvs*np.array([width,height])

    def max_grade(self,path):
        if len(path)<2:return 0.
        a=np.asarray(path[:-1]);b=np.asarray(path[1:])
        return float(np.asarray(self.grade_graph[a,b]).max())

def is_coastal_site(s):
    return port_site(s) or s["kind"] in ("crew_cove","pirate_harbour","hidden_anchorage")


def repair_island_settlements(sites,grid,z,hydro,nation,peak,avg,fine_land,width,height,env,core,risk,issues):
    """Use actual reachable dry terrain. Retain valid coordinates, not just
    the historical label 'terrain_screened'. Offshore waypoints are not towns."""
    h,w=z.shape;dx,dy=width/w,height/h;cfg=env.refinement
    sea=np.isfinite(z)&(z<=0)&(fine_land==0)&(hydro!=2)
    coast=periodic_distance(sea,dx,dy)
    # Same display sampling as render_geography: tiny rocks that disappear
    # from the regional map cannot act as independent populated islands.
    pw=min(2048,w);ph=round(h*pw/w)
    display_z=resize(np.nan_to_num(z,nan=-10000).astype(np.float32),pw,ph,Image.Resampling.BILINEAR)
    display_n=resize(nation,pw,ph,Image.Resampling.NEAREST)
    native=np.load("world_nation_mask.npy",allow_pickle=False)
    y,x=grid.y,grid.x;u,v=grid.uvs[:,0],grid.uvs[:,1]
    region_n=nation[y,x];co=coast[y,x];gpeak=peak[y,x]
    comp=grid.component
    nc=int(comp.max())+1 if len(comp) else 0
    comp_area=np.bincount(comp,minlength=nc)*dx*dy
    road_interior=np.zeros(nc,np.float32);np.maximum.at(road_interior,comp,co)
    native_checked=Path("elevation_5ft.tif").exists()
    results=[];withheld=[];added=[];changed=[];unpaired=[];paired=0
    for nid in (9,11):
        ns=np.flatnonzero(region_n==nid)
        # Native political borders and original elevation at exact proposed
        # coordinates, including multiple samples around their centre.
        ix=np.minimum(native.shape[1]-1,(u[ns]*native.shape[1]).astype(int))
        iy=np.minimum(native.shape[0]-1,(v[ns]*native.shape[0]).astype(int))
        px=np.minimum(pw-1,(u[ns]*pw).astype(int));py=np.minimum(ph-1,(v[ns]*ph).astype(int))
        good=(native[iy,ix]==nid)&(display_z[py,px]>5)&(display_n[py,px]==nid)&(fine_land[y[ns],x[ns]]>=.999)&(z[y[ns],x[ns]]>5)&(hydro[y[ns],x[ns]]==0)
        good &= risk[y[ns],x[ns]]<= (cfg["tharras_exposure_limit"] if nid==11 else env.rules["settlement_exposure_limit"])
        if native_checked and len(ns):
            import rasterio
            from rasterio.windows import Window
            with rasterio.open("elevation_5ft.tif") as src:
                ax=np.minimum(src.width-1,(u[ns]*src.width).astype(int));ay=np.minimum(src.height-1,(v[ns]*src.height).astype(int))
                x0=max(0,int(ax.min())-1);x1=min(src.width,int(ax.max())+2)
                y0=max(0,int(ay.min())-1);y1=min(src.height,int(ay.max())+2)
                zz=src.read(1,window=Window(x0,y0,x1-x0,y1-y0),masked=True).astype(np.float32).filled(np.nan)
                ix2=ax-x0;iy2=ay-y0
                vals=zz[iy2,ix2];good &= np.isfinite(vals)&(vals>5)
                for ox,oy in ((-1,0),(1,0),(0,-1),(0,1)):
                    q=zz[np.clip(iy2+oy,0,zz.shape[0]-1),np.clip(ix2+ox,0,zz.shape[1]-1)]
                    good &= np.isfinite(q)&(q>0)
        base=ns[good]
        # A substantial same-nation road component must reach a coastal
        # site AND useful inland terrain; tiny rock-only settlements move.
        coastal_nodes=base[(co[base]>=cfg["coastal_min_setback_mi"])&(co[base]<=cfg["coastal_max_setback_mi"])]
        coast_comps=np.intersect1d(np.unique(comp[coastal_nodes]),np.unique(comp[base[co[base]>=cfg["inland_min_setback_mi"]]]))
        candidate=base[np.isin(comp[base],coast_comps)&(comp_area[comp[base]]>=cfg["coastal_min_road_area_mi2"])&(road_interior[comp[base]]>=cfg["inland_min_setback_mi"])]
        coast_ids=candidate[(co[candidate]>=cfg["coastal_min_setback_mi"])&(co[candidate]<=cfg["coastal_max_setback_mi"])]
        inland_ids=candidate[co[candidate]>=cfg["inland_min_setback_mi"]]
        old=[s for s in sites if s["nation_id"]==nid]
        old.sort(key=lambda s:(s["kind"]!="pirate_seat",-rank(s),s["id"]))
        selected=[];selected_nodes=[]
        for site in old:
            uv=np.asarray(site["uv"],float);is_seat=site["kind"]=="pirate_seat"
            coastal=is_coastal_site(site)
            ids=coast_ids if coastal else inland_ids
            if is_seat:
                # Preserve the accepted seat and its particular island, even
                # if this small island only supports a capital and its harbour.
                ids=base[(co[base]<=cfg["coastal_max_setback_mi"])&(co[base]>=cfg["coastal_min_setback_mi"])]
                x0,y0,x1,y1=cfg["pirate_main_cluster_bbox_uv"]
                ids=ids[(u[ids]>=x0)&(u[ids]<=x1)&(v[ids]>=y0)&(v[ids]<=y1)]
            du=np.abs(u[ids]-uv[0]);dist=np.hypot(np.minimum(du,1-du)*width,(v[ids]-uv[1])*height)
            keep=dist<= (cfg["coastal_seat_max_move_mi"] if is_seat else cfg["coastal_max_move_mi"])
            if selected_nodes:
                minspacing=max(.09,min(.22,float(site.get("footprint_radius_mi",.05))+.06))
                for n in selected_nodes:
                    d=np.abs(u[ids]-u[n]);sep=np.hypot(np.minimum(d,1-d)*width,(v[ids]-v[n])*height)
                    keep &= sep>=minspacing
            ids=ids[keep];dist=dist[keep]
            if not len(ids):
                withheld.append({"id":site["id"],"name":site["name"],"nation_id":nid,"kind":site["kind"],"old_uv":site["uv"],"reason":"no_safe_connected_dry_site_within_search_radius"})
                issues.append({"site_id":site["id"],"reason":"coastal_settlement_unresolved_not_plotted"})
                continue
            # Keep existing exact location if its grid node passes all checks.
            near=int(np.argmin(dist));near_dist=float(dist[near])
            # A small location adjustment is intentional: stored marker and
            # routing grid start coincide; no disconnected last-mile segment.
            if near_dist<=.001:k=int(ids[near])
            else:
                score=dist + .14*np.clip(gpeak[ids]/20,0,4)
                if coastal:score+=.18*np.abs(co[ids]-.18)
                else:score+=.12*np.maximum(0,.25-co[ids])
                k=int(ids[np.argmin(score)])
            kv=grid.uv(k);movement=planar_dist(site["uv"],kv,width,height)
            rec=dict(site,uv=kv,previous_uv=site["uv"],offshore=False,
                location_matches_planning_mask=True,site_surface="dry_land",
                coastal_settlement=bool(coastal),coast_distance_mi=round(float(co[k]),3),
                elevation_ft=round(float(z[y[k],x[k]]),1),grade_pct=round(float(avg[y[k],x[k]]),2),
                peak_subcell_grade_pct=round(float(peak[y[k],x[k]]),2),
                smoke_exposure=round(float(risk[y[k],x[k]]),3),
                terrace_survey_required=bool(peak[y[k],x[k]]>10),
                road_component_area_mi2=round(float(comp_area[comp[k]]),3),
                native_dem_checked=bool(native_checked),needs_local_survey=True,
                status="coastal_land_and_road_verified")
            if nid==11:rec["smoke_shelter_required"]=bool(risk[y[k],x[k]]>.20)
            if movement>.001:
                changed.append(dict(id=site["id"],name=site["name"],nation_id=nid,old_uv=site["uv"],new_uv=kv,move_mi=round(movement,3)))
            selected.append(rec);selected_nodes.append(k)
        # Add genuinely inland places where the road network reaches
        # substantial terrain but the existing plan has only coastal coves.
        # On other components without a coastal town, add a feeder harbour.
        comp_sites=defaultdict(list)
        for s,k in zip(selected,selected_nodes):comp_sites[int(comp[k])].append((s,k))
        additions=0
        for c,members in sorted(comp_sites.items(),key=lambda item:-comp_area[item[0]]):
            if additions>=int(cfg["coastal_max_feeder_sites_per_nation"]):break
            if comp_area[c]<cfg["coastal_feeder_min_area_mi2"]:continue
            has_coast=any(is_coastal_site(s) for s,k in members)
            has_inland=any(not is_coastal_site(s) for s,k in members)
            if has_coast and has_inland:continue
            ids=(inland_ids if has_coast else coast_ids)
            ids=ids[comp[ids]==c]
            if not len(ids):continue
            pts=np.array([grid.xy[k] for _,k in members])
            dist=np.min(np.linalg.norm(grid.xy[ids,None,:]-pts[None,:,:],axis=2),axis=1)
            keep=(dist>=.12)&(dist<=2.)
            ids=ids[keep];dist=dist[keep]
            if not len(ids):continue
            # Prefer a low-grade bench, in walking distance of the existing town.
            score=.65*np.clip(gpeak[ids]/15,0,4)+np.abs(dist-.4)+.6*np.maximum(0,.22-co[ids]) if has_coast else .65*np.clip(gpeak[ids]/15,0,4)+np.abs(dist-.4)+.4*np.abs(co[ids]-.17)
            k=int(ids[np.argmin(score)])
            kind=("crew_hamlet" if nid==9 else "terrace_hamlet") if has_coast else ("crew_cove" if nid==9 else "fishing_village")
            name=members[0][0]["nation"]+" — "+("Inland crew hamlet" if nid==9 and has_coast else "Inland terrace hamlet" if has_coast else "Feeder harbour")+f" {additions+1:02d}"
            rec=dict(id=f"coastal-feeder-{nid}-{int(y[k])}-{int(x[k])}",name=name,nation_id=nid,nation=members[0][0]["nation"],
                kind=kind,size_class="village",manual=False,uv=grid.uv(k),footprint_radius_mi=.055,
                site_surface="dry_land",offshore=False,coastal_settlement=not has_coast,
                elevation_ft=round(float(z[y[k],x[k]]),1),grade_pct=round(float(avg[y[k],x[k]]),2),
                peak_subcell_grade_pct=round(float(peak[y[k],x[k]]),2),coast_distance_mi=round(float(co[k]),3),
                smoke_exposure=round(float(risk[y[k],x[k]]),3),native_dem_checked=bool(native_checked),needs_local_survey=True,
                road_component_area_mi2=round(float(comp_area[c]),3),terrace_survey_required=bool(peak[y[k],x[k]]>10),
                location_matches_planning_mask=True,status="coastal_hinterland_feeder")
            if nid==11:rec["smoke_shelter_required"]=bool(risk[y[k],x[k]]>.20)
            selected.append(rec);selected_nodes.append(k);comp_sites[c].append((rec,k));added.append(dict(id=rec["id"],name=name,nation_id=nid,kind=kind,uv=rec["uv"]));additions+=1
        for c,members in comp_sites.items():
            if not any(s["kind"]!="pirate_seat" for s,k in members):continue
            has_coast=any(is_coastal_site(s) for s,k in members)
            has_inland=any(not is_coastal_site(s) for s,k in members)
            if has_coast and has_inland:paired+=1
            else:
                info=dict(nation_id=nid,road_component=c,site_ids=[s["id"] for s,k in members],missing="inland" if has_coast else "coastal")
                unpaired.append(info);issues.append(dict(reason="coastal_hinterland_connection_needs_survey",**info))
        results.extend(selected)
    sites[:]=[s for s in sites if s["nation_id"] not in (9,11)]+results
    audit=dict(native_dem_checked=bool(native_checked),relocated_count=len(changed),withheld_count=len(withheld),added_feeder_count=len(added),
        relocated=changed,withheld=withheld,added=added,coast_inland_paired_components=paired,components_missing_feeder=unpaired,verified_sites_by_nation={str(n):sum(s["nation_id"]==n for s in results) for n in (9,11)})
    print("COAST AUDIT:",{k:v for k,v in audit.items() if not isinstance(v,list)},flush=True)
    return audit

def land_pass(z,hydro,nation,peak,avg,fine_land,sites,width,height,env,core,risk,issues):
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation<255)&(hydro!=2)&(fine_land>=.75)
    valid=land & ~np.isin(nation,[2,10,12,14]) & ~core & (risk<env.rules["plume_block_threshold"])
    h,w=z.shape;dx,dy=width/w,height/h
    cap_cfg=env.rules["road_max_grade_pct"]
    limits=np.array([float(cap_cfg.get(str(i),cap_cfg["default"])) for i in range(256)],np.float32)[nation]
    # Cross-slope is a cost and construction flag, not a grade rejection.
    # A path on the side of a hill can remain nearly level.
    preferred=limits.copy()
    preferred[np.isin(nation,[7,8])]=np.minimum(preferred[np.isin(nation,[7,8])],8.)
    hard=np.maximum(preferred,np.minimum(20.,preferred+float(env.refinement["road_extra_track_grade_pct"])))
    cost=(1+.40*(avg/np.maximum(preferred,1))**2+.30*(peak/np.maximum(preferred,1))**2
          +np.where(hydro==1,24,0)+8*risk)
    grid=RoadGrid(valid,cost,width,height,nation,z,preferred,hard)
    grid.coastal_audit=repair_island_settlements(sites,grid,z,hydro,nation,peak,avg,fine_land,width,height,env,core,risk,issues)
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
        max_grade=grid.max_grade(path)
        max_subcell=float(np.max(peak[grid.y[nodes],grid.x[nodes]]))
        # Major cart roads steeper than 8% are not silently advertised as
        # full trade roads; they need local grading or a gentler alignment.
        original_style=style
        preferred_grade=float(preferred[grid.y[nodes[0]],grid.x[nodes[0]]])
        road_cap=min(8.,preferred_grade) if style in ("trade_road","engineered_road") else preferred_grade
        if max_grade>road_cap+.001:style="mountain_track"
        roads.append(dict(id=rid,from_id=a["id"],to_id=b["id"],nation_id=a["nation_id"],
                          kind=style,points=points,length_mi=path_length(points,width,height),
                          max_grid_grade_pct=round(max_grade,3),max_subcell_grade_pct=round(max_subcell,2),
                          road_grade_limit_pct=round(float(hard[grid.y[nodes[0]],grid.x[nodes[0]]]),2),
                          preferred_grade_pct=round(road_cap,2),
                          direct_distance_mi=round(planar_dist(points[0],points[-1],width,height),3),
                          max_cross_slope_proxy_pct=round(max_subcell,2),
                          requested_kind=original_style,
                          needs_grade_survey=bool(max_subcell>max_grade+5 or style=="mountain_track"),
                          benching_survey_required=bool(max_subcell>max_grade+15),
                          status="provisional_corridor"))
        for u,v in zip(path,path[1:]):
            edge=tuple(sorted((u,v)));prev=edge_styles.get(edge)
            if prev is None or NETWORK_ORDER[style]>NETWORK_ORDER[prev]:edge_styles[edge]=style
            oy=int(grid.y[v]-grid.y[u]);ox=int(grid.x[v]-grid.x[u])
            if abs(ox)>grid.w//2:ox-=int(np.sign(ox))*grid.w
            if max(abs(ox),abs(oy))>1:
                # A knight step traverses the two cells along its interior.
                for t in (.30,.70):
                    iy=int(grid.y[u]+math.floor(.5+oy*t));ix=int((grid.x[u]+math.floor(.5+ox*t))%grid.w)
                    n=int(grid.id[iy,ix])
                    if n>=0 and hydro[iy,ix]==1:crossings.setdefault(n,[]).append(rid)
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
            cfg=env.refinement
            secondary=0
            direct=grid.distance(idx,bnodes)
            for k in np.argsort(dist[bnodes]):
                if k==target or secondary>=int(cfg["road_secondary_links_per_site"]):continue
                b2,j2=connected[int(k)]
                if direct[k]<=0 or direct[k]>cfg["road_secondary_radius_mi"]:continue
                p2=grid.unwind(idx,j2,pred)
                if not p2 or len(p2)<2:continue
                plen=path_length([grid.uv(n) for n in p2],width,height)
                if plen>direct[k]*cfg["road_secondary_max_detour"]:continue
                edges=[tuple(sorted(e)) for e in zip(p2,p2[1:])]
                if sum(e not in edge_styles for e in edges)/len(edges)<cfg["road_secondary_min_new_fraction"]:continue
                # Farms only need one access road; villages and larger places
                # gain alternate routes rather than gratuitous parallel tracks.
                if min(rank(a),rank(b2))<3:continue
                add_road(a,b2,p2,road_style(nid,a,b2))
                roads[-1]["network_role"]="secondary_connection";secondary+=1
            connected.append((a,idx))
    # Report fragmented terrain rather than invent links across cliffs.
    for (nid,comp),members in groups.items():
        if len(members)==1:
            issues.append(dict(reason="single_site_road_component_needs_harbour_or_local_survey",site_id=members[0][0]["id"],nation_id=nid))
    return grid,groups,roads,edge_styles,crossings,add_road,NETWORK_ORDER


def shortest_canal_survey(sea,z,nation,hydro,fine_block,features,env,coastal,open_component):
    """Find the shortest actual dry cut between the two specified local bays.
    Water approaches are routed separately and never counted as excavation.
    All distances are in physical miles, not raster UV units.
    """
    f=next((f for f in features if f.get("kind")=="canal"),None)
    if not f:return None,dict(status="unresolved",reason="missing_canal_feature")
    cfg=env.refinement
    authored=f.get("authored_points",f["points"])
    scale=np.array([sea.width,sea.height]);h,w=z.shape;dx=sea.width/w;dy=sea.height/h
    west,east=np.array([cfg["canal_west_bay_tip_uv"],cfg["canal_east_bay_tip_uv"]])*scale
    u0,v0,u1,v1=cfg["canal_bay_window_uv"]
    # Survey the canal at original DEM resolution rather than the coarser
    # world routing grid; the local window is small and fits in memory.
    native_survey=Path("elevation_5ft.tif").exists() and Path("world_nation_mask.npy").exists()
    if native_survey:
        import rasterio
        from rasterio.windows import Window
        from rasterio.enums import Resampling
        with rasterio.open("elevation_5ft.tif") as src:
            w,h=src.width,src.height;dx=sea.width/w;dy=sea.height/h
            x0=max(0,int(u0*w));x1=min(w,math.ceil(u1*w))
            y0=max(0,int(v0*h));y1=min(h,math.ceil(v1*h))
            zz=src.read(1,window=Window(x0,y0,x1-x0,y1-y0),masked=True).astype(np.float32).filled(np.nan)
        native=np.load("world_nation_mask.npy",allow_pickle=False)
        mx=np.minimum(native.shape[1]-1,((np.arange(x0,x1)+.5)/w*native.shape[1]).astype(int))
        my=np.minimum(native.shape[0]-1,((np.arange(y0,y1)+.5)/h*native.shape[0]).astype(int))
        nn=native[np.ix_(my,mx)]
        del native
        local_hydro=np.zeros(zz.shape,np.uint8)
        if Path("hydro_mask.tif").exists():
            with rasterio.open("hydro_mask.tif") as src:
                win=Window(x0/w*src.width,y0/h*src.height,(x1-x0)/w*src.width,(y1-y0)/h*src.height)
                local_hydro=src.read(1,window=win,out_shape=zz.shape,resampling=Resampling.nearest)
        # Political borders may be a little coarser than the shoreline DEM;
        # let native DEM determine water. Only Khordall or unassigned land
        # immediately adjacent to Khordall may be excavated.
        dry=zz>0
        unassigned_near_khordall=(nn==0)&(distance_transform_edt(nn!=8,sampling=(dy,dx))<=.10)
        dig_zone=(nn==8)|unassigned_near_khordall
    else:
        x0=max(0,int(u0*w));x1=min(w,math.ceil(u1*w))
        y0=max(0,int(v0*h));y1=min(h,math.ceil(v1*h))
        sl=np.s_[y0:y1,x0:x1];zz=z[sl];nn=nation[sl];local_hydro=hydro[sl]
        dry=(zz>0)|fine_block[sl]|(nn>0)
        dig_zone=(nn==8)|((nn==0)&(zz<=0))
    hh,ww=zz.shape
    origin=np.array([x0*dx,y0*dy]);cell=np.array([dx,dy])
    cy=np.clip(((np.arange(y0,y1)+.5)/h*sea.h).astype(int),0,sea.h-1)
    cx=np.clip(((np.arange(x0,x1)+.5)/w*sea.w).astype(int),0,sea.w-1)
    ccore,crisk=env.fields(sea.w,sea.h)
    hazard=(ccore|env.void_mask(sea.w,sea.h)|(crisk>=env.rules["plume_block_threshold"]))[np.ix_(cy,cx)]
    good=np.isfinite(zz)&(local_hydro!=2)&~hazard
    water=good&~dry
    dig=good&dry&dig_zone
    labels,_=label(water)
    yy,xx=np.mgrid[:hh,:ww]
    xy=np.stack([xx+.5,yy+.5],axis=-1)*cell+origin
    def unresolved(reason,**kw):
        return None,dict(status="unresolved",reason=reason,authored_points=authored,**kw)
    def nearest_seed(p):
        d=np.linalg.norm(xy-p,axis=-1);d[~water]=np.inf
        i=int(np.argmin(d))
        return (int(labels.flat[i]),float(d.flat[i]))
    lw,dw=nearest_seed(west);le,de=nearest_seed(east)
    if not lw or not le or max(dw,de)>cfg["canal_bay_snap_mi"]:
        return unresolved("authored_bay_tip_not_on_surveyable_water",seed_snap_mi=[dw,de])
    if lw==le:return unresolved("both_bay_seeds_reach_same_local_water_component",seed_snap_mi=[dw,de])
    # Only shoreline cells of the specifically chosen opposing bays.
    from scipy.ndimage import binary_dilation
    shore=binary_dilation(dig)
    rad=cfg["canal_tip_search_mi"]
    A=np.argwhere((labels==lw)&shore&(np.linalg.norm(xy-west,axis=-1)<=rad))
    B=np.argwhere((labels==le)&shore&(np.linalg.norm(xy-east,axis=-1)<=rad))
    if not len(A) or not len(B):return unresolved("no_opposing_diggable_shores",shore_counts=[len(A),len(B)])
    aa=xy[A[:,0],A[:,1]];bb=xy[B[:,0],B[:,1]]
    # Test all shore pairs within the max cut distance; they are local
    # (normally tens of cells). Exact segment/grid intersections measure dry length.
    pairs=cKDTree(bb).query_ball_point(aa,cfg["canal_max_length_mi"])
    best=None;tested=0
    for i,js in enumerate(pairs):
        a=aa[i]
        for j in js:
            b=bb[j];d=b-a;length=float(np.linalg.norm(d))
            if length<1e-8:continue
            g0=(a-origin)/cell;g1=(b-origin)/cell;gd=g1-g0
            ts=[0.,1.]
            for k in range(2):
                if abs(gd[k])>1e-10:
                    lines=np.arange(math.floor(min(g0[k],g1[k]))+1,math.ceil(max(g0[k],g1[k])))
                    ts.extend(((lines-g0[k])/gd[k]).tolist())
            ts=np.unique(np.clip(ts,0,1));t=.5*(ts[:-1]+ts[1:])
            ij=np.floor(g0+t[:,None]*gd).astype(int);ix=ij[:,0];iy=ij[:,1]
            if np.any(~good[iy,ix]):continue
            ds=dry[iy,ix]
            start=np.flatnonzero(ds&~np.r_[False,ds[:-1]])
            end=np.flatnonzero(ds&~np.r_[ds[1:],False])
            if len(start)!=1 or ds[0] or ds[-1]:continue
            lo,hi=int(start[0]),int(end[0])
            if not np.all(dig[iy[lo:hi+1],ix[lo:hi+1]]):continue
            if not np.all(labels[iy[:lo],ix[:lo]]==lw) or not np.all(labels[iy[hi+1:],ix[hi+1:]]==le):continue
            # Reject a zero-width diagonal corner between forbidden cells.
            if any(not (good[iy[k],ix[k+1]] and good[iy[k+1],ix[k]]) for k in range(len(iy)-1) if iy[k]!=iy[k+1] and ix[k]!=ix[k+1]):continue
            cut=length*float(ts[hi+1]-ts[lo]);high=float(np.max(zz[iy[lo:hi+1],ix[lo:hi+1]]))
            tested+=1
            # True shortest dry cut first. Within floating-point equality,
            # prefer lower excavation and proximity to the intended neck.
            key=(round(cut,9),high,float(np.linalg.norm((a+b)/2-(west+east)/2)),length)
            if best is None or key<best[:4]:
                best=(*key,i,j,a+d*ts[lo],a+d*ts[hi+1])
    if best is None:return unresolved("no_valid_single_dry_cut_between_selected_bays",shore_counts=[len(A),len(B)])
    cut,high,_,length,i,j,shore_a,shore_b=best
    # Connect each selected shore cell to real open-water coarse portals
    # by a fine-grid WATER ONLY route. Strongly separate excavation and sea.
    inds=np.arange(hh*ww,dtype=np.int32).reshape(hh,ww);aa2=[];bb2=[];cc=[]
    for oy,ox in [(0,1),(1,0),(1,1),(1,-1)]:
        ya,yb=slice(0,hh-oy),slice(oy,hh)
        xa,xb=(slice(0,ww-1),slice(1,ww)) if ox==1 else ((slice(1,ww),slice(0,ww-1)) if ox==-1 else (slice(None),slice(None)))
        ok=water[ya,xa]&water[yb,xb]
        if ox and oy:ok &= water[ya,xb]&water[yb,xa]
        n=inds[ya,xa][ok];m=inds[yb,xb][ok];d=np.full(len(n),math.hypot(ox*dx,oy*dy),np.float32)
        aa2.extend((n,m));bb2.extend((m,n));cc.extend((d,d))
    local=coo_matrix((np.concatenate(cc),(np.concatenate(aa2),np.concatenate(bb2))),shape=(hh*ww,hh*ww)).tocsr()
    near=np.flatnonzero(sea.component==open_component)
    q=sea.xy[near];ij=np.floor((q-origin)/cell).astype(int)
    keep=(ij[:,0]>=0)&(ij[:,0]<ww)&(ij[:,1]>=0)&(ij[:,1]<hh)
    near=near[keep];q=q[keep];ij=ij[keep]
    ni=ij[:,1]*ww+ij[:,0]
    def approach(yx,lab):
        src=int(yx[0]*ww+yx[1]);dist,pred=dijkstra(local,directed=False,indices=src,return_predecessors=True)
        k=np.flatnonzero((labels.flat[ni]==lab)&np.isfinite(dist[ni]))
        if not len(k):return None
        k=int(k[np.argmin(dist[ni[k]]+np.linalg.norm(xy.reshape(-1,2)[ni[k]]-q[k],axis=1))])
        ns=sea.unwind(src,int(ni[k]),pred);pts=xy.reshape(-1,2)[ns]
        return int(near[k]),np.vstack([q[k],pts[::-1]])
    west_route=approach(A[i],lw);east_route=approach(B[j],le)
    if west_route is None or east_route is None:
        return unresolved("shortest_cut_found_but_no_safe_open_water_approach",estimated_dry_cut_mi=round(cut,3),excavation_points=(np.array([shore_a,shore_b])/scale).tolist())
    a,wp=west_route;b,ep=east_route
    west_points=np.vstack([wp,shore_a]);east_points=np.vstack([shore_b,ep[::-1]])
    full=np.vstack([west_points,east_points])
    # Remove duplicate centres caused by coincident coarse and fine nodes.
    full=full[np.r_[True,np.linalg.norm(np.diff(full,axis=0),axis=1)>1e-9]]
    total=float(np.linalg.norm(np.diff(full,axis=0),axis=1).sum())
    g=sea.graph.copy();rows=np.repeat(np.arange(g.shape[0],dtype=np.int32),np.diff(g.indptr))
    ddx=np.abs(sea.x[rows]-sea.x[g.indices]);ddx=np.minimum(ddx,sea.w-ddx)*sea.dx
    g.data=np.hypot(ddx,(sea.y[rows]-sea.y[g.indices])*sea.dy).astype(np.float32)
    detour=float(dijkstra(g,directed=True,indices=a)[b]);del g,rows,ddx
    if not np.isfinite(detour) or a==b or sea.graph[a,b]!=0 or sea.graph[b,a]!=0:
        return unresolved("invalid_open_water_portal_pair",estimated_dry_cut_mi=round(cut,3))
    effort=(total-cut)*1.0+cut*1.5+.12
    pts=(full/scale).tolist()
    sea.graph=(sea.graph+coo_matrix((np.array([effort,effort],np.float32),([a,b],[b,a])),shape=sea.graph.shape).tocsr()).tocsr()
    sea.canal_polyline=(a,b,pts)
    return (a,b,effort),dict(status="proposed_navigable_cut_not_built",
        survey_method="minimum_contiguous_dry_crossing_between_selected_bays",
        authored_points=authored,points=pts,excavation_points=(np.array([shore_a,shore_b])/scale).tolist(),
        shoreline_mouth_uv=(np.array([shore_a,shore_b])/scale).tolist(),
        west_approach_points=(west_points/scale).tolist(),east_approach_points=(east_points/scale).tolist(),
        passage_length_mi=round(total,3),estimated_dry_cut_mi=round(cut,3),
        water_approach_length_mi=round(total-cut,3),max_cut_elevation_ft=round(high,1),
        natural_safe_detour_mi=round(detour,3),saved_mi=round(detour-total,3),
        physical_shortcut=bool(detour>total),candidate_pairs_tested=tested,
        cost_weighted_miles=round(effort,3),planning_grid_ft=round(min(dx,dy)*5280,1),
        native_dem_survey=bool(native_survey),requires_engineering_survey=True)

def uses_canal(nodes,canal):
    return bool(canal and any({a,b}=={canal[0],canal[1]} for a,b in zip(nodes,nodes[1:])))


def smooth_shipping(nodes,sea,valid,canal,tolerance_mi=.16):
    """Conservative route smoothing in unwrapped grid coordinates.
    The single surveyed canal edge remains exact; endpoints never move.
    """
    raw=np.asarray(sea.uvs[nodes],float)*[sea.width,sea.height]
    # Continuous x across 360-degree seam.
    raw[:,0]=np.unwrap(raw[:,0]*2*np.pi/sea.width)*sea.width/(2*np.pi)
    dx,dy=sea.dx,sea.dy
    def safe_segment(a,b):
        # Supercover by traversal of all grid-boundary crossings. Corner
        # touches require both adjacent side cells, just like the graph.
        pa=a/[dx,dy];pb=b/[dx,dy];d=pb-pa
        # Dense samples plus exact boundary intersections, then check
        # neighbouring cells at an exact crossing.
        ts=[0.,1.]
        for dim in (0,1):
            if abs(d[dim])>1e-10:
                for q in range(math.floor(min(pa[dim],pb[dim]))+1,math.ceil(max(pa[dim],pb[dim]))):
                    t=(q-pa[dim])/d[dim]
                    if 0<t<1:ts.append(t)
        ts=np.unique(np.array(ts))
        mids=(ts[:-1]+ts[1:])*.5
        t=np.r_[ts,mids];p=pa+t[:,None]*d
        # Check cells on both sides of boundaries; normal points duplicate.
        for ox,oy in ((-1e-8,-1e-8),(-1e-8,1e-8),(1e-8,-1e-8),(1e-8,1e-8)):
            x=np.floor(p[:,0]+ox).astype(int)%sea.w;y=np.floor(p[:,1]+oy).astype(int)
            if np.any((y<0)|(y>=sea.h)):return False
            if not np.all(valid[y,x]):return False
        return True
    def smooth_part(p):
        if len(p)<3:return p
        # Iterative constrained RDP: preserve real excursions, and never
        # replace a path with a line crossing a blocked cell.
        keep={0,len(p)-1};stack=[(0,len(p)-1)]
        while stack:
            i,j=stack.pop()
            if j<=i+1:continue
            a,b=p[i],p[j];d=b-a;L=np.linalg.norm(d)
            mid=p[i+1:j]-a
            if L>1e-8:
                q=np.clip((mid@d)/(L*L),0,1)
                err=np.linalg.norm(mid-q[:,None]*d,axis=1)
            else:err=np.linalg.norm(mid,axis=1)
            m=int(np.argmax(err))+i+1
            if float(err[m-i-1])<=tolerance_mi and L>1e-8 and safe_segment(a,b):continue
            if err[m-i-1]<1e-9:m=(i+j)//2
            keep.add(m);stack.extend(((i,m),(m,j)))
        s=p[sorted(keep)]
        if len(s)<3:return s
        out=[s[0]]
        for i in range(1,len(s)-1):
            a,b,c=s[i-1:i+2];la=np.linalg.norm(b-a);lb=np.linalg.norm(c-b)
            if min(la,lb)<1e-9:out.append(b);continue
            # Do not flatten pronounced tacks. Round smaller grid-induced
            # bends using a local quadratic, then verify every chord.
            dot=float(np.dot((b-a)/la,(c-b)/lb))
            if dot<-.10:out.append(b);continue
            r=min(.22,.30*la,.30*lb)
            ap=b+(a-b)*(r/la);cp=b+(c-b)*(r/lb)
            t=np.linspace(0,1,6)[:,None]
            curve=(1-t)**2*ap+2*(1-t)*t*b+t*t*cp
            if all(safe_segment(x,y) for x,y in zip(curve,curve[1:])):
                out.extend(curve)
            else:out.append(b)
        out.append(s[-1])
        if not all(safe_segment(a,b) for a,b in zip(out,out[1:])):
            # RDP alone is already collision-checked.
            return s
        return np.asarray(out)
    chunks=[];start=0
    for i,(a,b) in enumerate(zip(nodes,nodes[1:])):
        if canal and {a,b}=={canal[0],canal[1]}:
            chunks.append(smooth_part(raw[start:i+1]))
            if hasattr(sea,"canal_polyline"):
                ca,cb,pts=sea.canal_polyline
                interior=np.asarray(pts if a==ca else pts[::-1],float)[1:-1]*[sea.width,sea.height]
                if len(interior):
                    # align unwrapped longitude with the preceding portal
                    interior[:,0]+=round((raw[i,0]-sea.xy[a,0])/sea.width)*sea.width
                    chunks.append(interior)
            start=i+1
    chunks.append(smooth_part(raw[start:]))
    result=np.concatenate(chunks,axis=0)/[sea.width,sea.height]
    result[:,0]%=1
    # Higher precision to preserve valid close-to-boundary segments.
    return np.round(result,9).tolist()

def sample_route_cells(points,sea):
    # Sample continuously along the displayed geometry (including seam).
    if not points:return np.empty(0,int),np.empty(0,int)
    p=np.asarray(points,float)*[sea.w,sea.h]
    p[:,0]=np.unwrap(p[:,0]*2*np.pi/sea.w)*sea.w/(2*np.pi)
    samples=[p[:1]]
    for a,b in zip(p,p[1:]):
        n=max(1,int(math.ceil(np.linalg.norm(b-a)*4)))
        samples.append(a+(b-a)*np.linspace(0,1,n+1)[1:,None])
    q=np.concatenate(samples)
    return np.clip(np.floor(q[:,1]).astype(int),0,sea.h-1),np.floor(q[:,0]).astype(int)%sea.w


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
    # A single storm is not a permanent blockade. Combined risk is penalised;
    # permanent cores/void and severe ensemble-wide risk remain forbidden.
    hazard=env.void_mask(sw,sh)|core|(risk>=env.rules["plume_block_threshold"])
    weather=env.sea_risks(sw,sh)
    masks=[dict(kind="void_sea",**env.rules["void_exclusion"])]+[dict(kind="smoke_circle",**v) for v in env.vents]
    valid=~land & ~hazard & np.isfinite(depth)
    closure=np.zeros_like(valid);extended=np.zeros_like(valid)
    circle=next((q for q in env.vents if q["name"].lower() in ("smoke circle 1","circle 1","khordall strait circle")),None)
    if circle is None and hasattr(env,"base"):
        base=env.base
        a,b=VENTS[0]["uv"]
        if env.rules["smoke_coordinate_space"]=="scene_uv":
            a=(a-base.xoff)/base.nw;b=(b-base.yoff)/base.nh
        if env.vents:
            q=min(env.vents,key=lambda v:planar_dist(v["uv"],[a,b],width,height))
            if planar_dist(q["uv"],[a,b],width,height)<=2.:circle=q
    if env.refinement.get("close_southern_strait",True) and circle is None:
        raise ValueError("Circle 1 not recognised: name it Smoke Circle 1 or Khordall Strait Circle in the existing geography rules.")
    if env.refinement.get("close_southern_strait",True) and circle:
        u,v=map(float,circle["uv"]);col=int(np.clip(u*sw,0,sw-1))
        start=int(np.clip(v*sh,0,sh-1));end=min(sh,max(start+1,math.ceil(env.refinement["southern_strait_end_v"]*sh)))
        # Block both directions and diagonal corner cuts. This is a
        # scheduled-shipping restriction, not a physical land or smoke barrier.
        closure[start:end,max(0,col-1):min(sw,col+2)]=True
        extended[start:,max(0,col-1):min(sw,col+2)]=True
        masks.append(dict(kind="closed_southern_strait_lane",coordinate_space="raster_uv",
            u=u,v0=v,v1=end/sh,status="regular_shipping_closed_not_physical_obstacle",
            reason="All legal strait trade via Pirate Seat; local sailing retained outside closed crossing"))
    valid &= ~closure
    coastal=periodic_distance(land,width/sw,height/sh)
    cost=1+.35*np.exp(-coastal/.45)+.25*np.exp(-np.maximum(-depth,0)/60)+9*risk
    sea=Grid(valid,cost,width,height,wind=env.wind_fields(sw,sh),wind_ref=env.wind_ref)
    # Candidate approaches are in open water just off a land cell. Search
    # across the seam with a tiled KD tree. No made-up dock line over land.
    if not len(sea.cells):raise ValueError("No safe sea cells")
    open_component=int(np.argmax(np.bincount(sea.component)))
    open_nodes=np.flatnonzero(sea.component==open_component).astype(np.int32)
    canal,canal_audit=shortest_canal_survey(sea,z,nation,hydro,fine_block,features,env,coastal,open_component)
    if canal:print("CANAL: shortest excavation",canal_audit["estimated_dry_cut_mi"],"mi; full passage",canal_audit["passage_length_mi"],"mi; saving",canal_audit["saved_mi"],"mi",flush=True)
    if not canal:
        issues.append(dict(reason="canal_survey_unresolved",details=canal_audit))
        print("CANAL UNRESOLVED: ",canal_audit,flush=True)
    near=sea.nodes_at(coastal<=max(width/sw,height/sh)*2)
    near=near[sea.component[near]==open_component]
    if not len(near):raise ValueError("No accessible coastal water; inspect your masks")
    coords=sea.xy[near]
    tree=cKDTree(np.concatenate([coords+[-width,0],coords,coords+[width,0]]))
    def nearest_water(xy):
        d,k=tree.query(xy)
        return near[np.asarray(k)%len(near)],d
    gateways=[];port_lookup={};g_nodes={}
    customs_valid=valid&~extended
    # Use the stricter route graph for customs legs, preventing a wind-driven
    # long detour round the southern end of the local shipping restriction.
    # Retain the usual graph for unrelated open-ocean traffic and local ferries.
    if np.any(extended):
        ok=customs_valid[sea.y,sea.x]
        cg=sea.graph.tocoo()
        good=ok[cg.row]&ok[cg.col]
        customs_graph=coo_matrix((cg.data[good],(cg.row[good],cg.col[good])),shape=cg.shape).tocsr()
        del cg
    else:customs_graph=sea.graph
    def track_using(graph,a,b):
        if a==b:return [int(a)],0.
        dist,pred=dijkstra(graph,directed=True,indices=a,return_predecessors=True)
        if not np.isfinite(dist[b]):return None,None
        return sea.unwind(a,b,pred),float(dist[b])
    def gateway(site,sea_node,landing=None,gap=0.):
        gid=f"gateway-{len(gateways)+1:03d}"
        g=dict(id=gid,site_id=site["id"],site_name=site["name"],nation_id=site["nation_id"],
            site_kind=site["kind"],settlement_uv=site["uv"],approach_uv=sea.uv(sea_node),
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
        explicit=[m for m in members if is_coastal_site(m[0]) or m[0]["kind"]=="canal_city"]
        if not explicit and nid in (9,11):
            issues.append(dict(reason="inland_component_needs_coastal_feeder_site",nation_id=nid,site_ids=[s["id"] for s,k in members]))
            continue
        if not explicit:explicit=[max(members,key=lambda k:rank(k[0]))]
        used=set()
        explicit.sort(key=lambda m:m[0]["kind"]!="pirate_seat")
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
    seat_g=next((g for g in gateways if g["site_kind"]=="pirate_seat" and g["nation_id"]==9),None)
    if seat_g:
        hub_node=g_nodes[seat_g["id"]]
        hub_out,hub_out_pred=dijkstra(customs_graph,directed=True,indices=hub_node,return_predecessors=True)
        hub_in,hub_in_pred=dijkstra(customs_graph.T.tocsr(),directed=True,indices=hub_node,return_predecessors=True)
    def customs_leg(i,j):
        if i==j:return [int(i)],0.
        if seat_g and i==hub_node:
            if not np.isfinite(hub_out[j]):return None,None
            return sea.unwind(i,j,hub_out_pred),float(hub_out[j])
        if seat_g and j==hub_node:
            if not np.isfinite(hub_in[i]):return None,None
            return sea.unwind(j,i,hub_in_pred)[::-1],float(hub_in[i])
        return track_using(customs_graph,i,j)
    def requires_customs(a,b,kind):
        n,m=a["nation_id"],b["nation_id"]
        if n==m or kind in ("ferry","crew_passage","salt_shipping","industrial_shipping","platform_ferry","canal_passage"):return False
        return 9 in (n,m) or (8 in (n,m) and any(k in (n,m) for k in env.refinement["customs_khordall_partner_nations"]))
    def sea_distance(a,b):return planar_dist(a["approach_uv"],b["approach_uv"],width,height)
    def connected(a,b):return sea.component[g_nodes[a["id"]]]==sea.component[g_nodes[b["id"]]]
    def link(a,b,kind,cargo=None,note=None,forced=None):
        key=tuple(sorted((a["id"],b["id"])))+("canal_freight" if kind=="canal_freight" else "",)
        if key in links:return
        customs=requires_customs(a,b,kind)
        hub=g_nodes[seat_g["id"]] if customs and seat_g else None
        if customs and hub is None:
            issues.append(dict(reason="pirate_customs_required_but_seat_gateway_unresolved",from_id=a["id"],to_id=b["id"],kind=kind));return
        if forced is not None:
            nodes,back,effort,back_effort=forced
            if customs and (hub not in nodes or hub not in back):
                issues.append(dict(reason="freight_missing_required_pirate_customs_stop",from_id=a["id"],to_id=b["id"]));return
        elif kind=="canal_passage":
            nodes=[g_nodes[a["id"]],g_nodes[b["id"]]]
            back=nodes[::-1];effort=back_effort=canal[2]
        elif customs:
            ai,bi=g_nodes[a["id"]],g_nodes[b["id"]]
            p1,e1=customs_leg(ai,hub);p2,e2=customs_leg(hub,bi)
            q1,f1=customs_leg(bi,hub);q2,f2=customs_leg(hub,ai)
            if any(q is None for q in (p1,p2,q1,q2)):
                issues.append(dict(reason="no_legal_northern_customs_route",from_id=a["id"],to_id=b["id"],kind=kind));return
            nodes=p1+p2[1:];back=q1+q2[1:];effort=e1+e2;back_effort=f1+f2
        else:
            nodes,effort=sea.track(g_nodes[a["id"]],g_nodes[b["id"]])
            back,back_effort=sea.track(g_nodes[b["id"]],g_nodes[a["id"]])
        if nodes is None or back is None:
            issues.append(dict(reason="no_safe_sea_route",from_id=a["id"],to_id=b["id"],kind=kind));return
        if len(nodes)<2:
            issues.append(dict(reason="shared_approach_needs_local_connection",from_id=a["id"],to_id=b["id"]));return
        links.add(key)
        def raw_points(path):
            out=[sea.uv(path[0])]
            for a,b in zip(path,path[1:]):
                if canal and {a,b}=={canal[0],canal[1]} and hasattr(sea,"canal_polyline"):
                    ca,cb,poly=sea.canal_polyline
                    out.extend((poly if a==ca else poly[::-1])[1:-1])
                out.append(sea.uv(b))
            return out
        raw=raw_points(nodes);raw_return=raw_points(back)
        def smooth_with_stop(path):
            mask=customs_valid if customs else valid
            # Split around the stop: smoothing must never cut off the actual
            # customs harbour waypoint. Both directions call there.
            if hub is not None and hub in path[1:-1]:
                k=path.index(hub)
                return smooth_shipping(path[:k+1],sea,mask,canal,env.refinement["canal_smooth_tolerance_mi"])+smooth_shipping(path[k:],sea,mask,canal,env.refinement["canal_smooth_tolerance_mi"])[1:]
            return smooth_shipping(path,sea,mask,canal,env.refinement["canal_smooth_tolerance_mi"])
        pts=smooth_with_stop(nodes);ret=smooth_with_stop(back)
        fy,fx=sample_route_cells(pts,sea);by,bx=sample_route_cells(ret,sea)
        ry,rx=sample_route_cells(raw,sea);sy,sx=sample_route_cells(raw_return,sea)
        fy=np.r_[fy,ry];fx=np.r_[fx,rx];by=np.r_[by,sy];bx=np.r_[bx,sx]
        threshold=env.rules["plume_block_threshold"]
        weather_audit={}
        for name,field in weather.items():
            peak1=float(np.max(field[fy,fx]));peak2=float(np.max(field[by,bx]))
            weather_audit[name]=dict(outward_peak=round(peak1,3),return_peak=round(peak2,3),
                    outward_weather_hold=peak1>=threshold,return_weather_hold=peak2>=threshold,
                    outward_smoke_caution=peak1>=.30,return_smoke_caution=peak2>=.30)
        routes.append(dict(id=f"sea-{len(routes)+1:03d}",from_id=a["id"],to_id=b["id"],
          nations=[a["nation_id"],b["nation_id"]],kind=kind,cargo=cargo or [],
          note=note or "",points=pts,length_mi=path_length(pts,width,height),
          pirate_customs_required=bool(customs),pirate_customs_gateway_id=seat_g["id"] if customs else None,
          customs_stop_uv=seat_g["approach_uv"] if customs else None,
          customs_stop_site_id=seat_g["site_id"] if customs else None,
          raw_grid_points=raw,raw_return_grid_points=raw_return,raw_grid_length_mi=path_length(raw,width,height),
          raw_return_grid_length_mi=path_length(raw_return,width,height),weather_scenarios=weather_audit,
          weather_hold_in=[n for n,v in weather_audit.items() if v["outward_weather_hold"] or v["return_weather_hold"]],
          weather_caution_in=[n for n,v in weather_audit.items() if v["outward_smoke_caution"] or v["return_smoke_caution"]],
          return_points=ret,return_length_mi=path_length(ret,width,height),
          outward_weighted_miles=round(effort,3),return_weighted_miles=round(back_effort,3),
          outward_max_smoke_exposure=round(float(np.max(risk[sea.y[nodes],sea.x[nodes]])),3),
          return_max_smoke_exposure=round(float(np.max(risk[sea.y[back],sea.x[back]])),3),
          uses_proposed_canal=uses_canal(nodes,canal),return_uses_proposed_canal=uses_canal(back,canal),
          status="provisional_route_not_navigation_survey"))
        return routes[-1]
    def plan_canal_freight():
        # Actual voyages, not a line between two entrances. Compute all
        # approaches without the tunnel/cut, then explicitly use it exactly once.
        if not canal or len(canal_gates)!=2:return
        ca,cb,eff=canal
        natural=customs_graph.copy()
        natural[ca,cb]=0;natural[cb,ca]=0;natural.eliminate_zeros()
        rev=natural.T.tocsr()
        da,pa=dijkstra(natural,directed=True,indices=ca,return_predecessors=True)
        db,pb=dijkstra(natural,directed=True,indices=cb,return_predecessors=True)
        ia,qa=dijkstra(rev,directed=True,indices=ca,return_predecessors=True)
        ib,qb=dijkstra(rev,directed=True,indices=cb,return_predecessors=True)
        del rev
        def from_mouth(n,p,idx):return sea.unwind(n,idx,p)
        def into_mouth(n,p,idx):
            q=sea.unwind(n,idx,p);return q[::-1] if q is not None else None
        # Each endpoint must belong to a different natural harbour catchment.
        # Restrict the west origins to real Khordall settlements, not the
        # virtual mouths themselves; east destinations can be external trade.
        east_a=sea.uvs[ca][0]>sea.uvs[cb][0]
        if east_a:
            ca,cb=cb,ca;da,db=db,da;pa,pb=pb,pa;ia,ib=ib,ia;qa,qb=qb,qa
        def node(g):return g_nodes[g["id"]]
        # Initial geographic side test; the loop and detour tests below
        # determine whether those ports can actually use the surveyed cut.
        # Do not use prevailing wind effort alone to define a water basin.
        cutmid=(sea.uvs[ca][0]+sea.uvs[cb][0])*.5
        def west(g):return g["approach_uv"][0]<cutmid
        def east(g):return g["approach_uv"][0]>cutmid
        # The city can have a separate genuine harbour, but mouth-to-mouth
        # or city-to-itself is not counted as a through freight journey.
        west_ports=[g for g in bynation[8] if g["site_kind"]!="canal_city" and west(g)]
        west_ports.sort(key=lambda g: (g["site_kind"]!="export_port",da[node(g)]+ia[node(g)]))
        east_dom=[g for g in bynation[8] if g["site_kind"]!="canal_city" and east(g)]
        east_ext=[g for g in bynation[9] if g["site_kind"]=="pirate_seat" and east(g)]
        # No direct Brythos substitute: exports must clear Pirate Seat.
        a_results=[]
        for tag,dests,cargo in (("east_khordall",east_dom,["grain","livestock","salt"]),
                                ("strait_exports",east_ext,["food","manufactured_goods"])):
            candidates=[]
            dests=sorted(dests,key=lambda g:(g["site_kind"]!="export_port",db[node(g)]+ib[node(g)]))[:8]
            for a in west_ports[:8]:
                i=node(a)
                for b in dests:
                    j=node(b)
                    if i==j or a["site_id"]==b["site_id"]:continue
                    f1=into_mouth(ca,qa,i);f2=from_mouth(cb,pb,j)
                    r1=into_mouth(cb,qb,j);r2=from_mouth(ca,pa,i)
                    if any(p is None for p in (f1,f2,r1,r2)):continue
                    f=f1+f2;back=r1+r2
                    if len(set(f))!=len(f) or len(set(back))!=len(back):continue
                    if not uses_canal(f,canal) or not uses_canal(back,canal):continue
                    fw=float(ia[i]+eff+db[j]);bw=float(ib[j]+eff+da[i])
                    candidates.append((fw+bw,a,b,f,back,fw,bw))
            # Compare natural detour for a few candidate services. Keep the
            # best competitive route; do not fabricate a pointless loop.
            best=None
            for total,a,b,f,back,fw,bw in sorted(candidates,key=lambda t:t[0])[:6]:
                d1=dijkstra(natural,directed=True,indices=node(a))[node(b)]
                d2=dijkstra(natural,directed=True,indices=node(b))[node(a)]
                ratio=total/(float(d1+d2) or 1e-9)
                if ratio>1.35:continue
                value=total*(.7+.3*ratio)
                if best is None or value<best[0]:
                    best=(value,a,b,f,back,fw,bw,ratio,float(d1+d2))
            if best:
                _,a,b,f,back,fw,bw,ratio,normal=best
                r=link(a,b,"canal_freight",cargo,"Proposed scheduled through-canal freight service",forced=(f,back,fw,bw))
                if r is not None:
                    r.update(service=tag,via_canal_required=True,round_trip_effort_without_canal=round(normal,3),
                             canal_effort_ratio=round(ratio,3),status="proposed_through_canal_service")
                    a_results.append(dict(route_id=r["id"],service=tag,from_site=a["site_name"],to_site=b["site_name"],effort_ratio=round(ratio,3)))
            else:
                issues.append(dict(reason="no_competitive_through_canal_service",service=tag,west_ports=len(west_ports),east_ports=len(dests),candidate_paths=len(candidates)))
        canal_audit["scheduled_freight_services"]=a_results
        print("Canal through-freight services:",a_results,flush=True)
        del natural,da,db,ia,ib,pa,pb,qa,qb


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
        if nid==9:return [g for g in gs if g["site_kind"]=="pirate_seat"]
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
            if requires_customs(a,b,kind):
                if not seat_g:continue
                ai,bi,hi=g_nodes[a["id"]],g_nodes[b["id"]],g_nodes[seat_g["id"]]
                if ai==hi: pairs2=[(hi,bi),(bi,hi)]
                elif bi==hi:pairs2=[(ai,hi),(hi,ai)]
                else:pairs2=[(ai,hi),(hi,bi),(bi,hi),(hi,ai)]
                efforts=[customs_leg(i,j)[1] for i,j in pairs2]
                d=sum(efforts) if all(e is not None for e in efforts) else float("inf")
            else:
                dist,_=sea.search(g_nodes[a["id"]]);back_dist,_=sea.search(g_nodes[b["id"]])
                d=float(dist[g_nodes[b["id"]]]+back_dist[g_nodes[a["id"]]])
            if np.isfinite(d) and (best is None or d<best[0]):best=(d,a,b)
        if best:link(best[1],best[2],kind,req.get("cargo"),req.get("note"))
        else:issues.append(dict(reason="no_legal_trade_route",nation_ids=[n,m],kind=kind))
    print("Sea: testing scheduled cross-canal cargo voyages...",flush=True)
    plan_canal_freight()
    canal_audit["other_shipping_links_using_canal"]=sum(r["kind"]!="canal_passage" and (r["uses_proposed_canal"] or r["return_uses_proposed_canal"]) for r in routes)
    # Audit geometry as well as metadata. Every regular customs link must
    # include the actual harbour and avoid the southern restricted strip.
    def crosses(points,mask):
        yy,xx=sample_route_cells(points,sea);return bool(np.any(mask[yy,xx]))
    bypass=[r["id"] for r in routes if crosses(r["points"],closure) or crosses(r["return_points"],closure)]
    missing=[]
    for r in routes:
        if not r["pirate_customs_required"]:continue
        stop=np.asarray(r["customs_stop_uv"])
        if any(np.min(np.linalg.norm(np.asarray(r[key])-stop,axis=1))>1e-6 or crosses(r[key],extended) for key in ("points","return_points")):missing.append(r["id"])
    if bypass or missing:
        bad=set(bypass+missing)
        issues.append(dict(reason="routes_withheld_for_customs_or_closed_lane_violation",route_ids=sorted(bad)))
        routes[:]=[r for r in routes if r["id"] not in bad]
    # If routes were withheld, clean the canal freight references too.
    retained={r["id"] for r in routes}
    canal_audit["scheduled_freight_services"]=[q for q in canal_audit.get("scheduled_freight_services",[]) if q["route_id"] in retained]
    canal_audit["other_shipping_links_using_canal"]=sum(r["kind"]!="canal_passage" and (r["uses_proposed_canal"] or r["return_uses_proposed_canal"]) for r in routes)
    sea.customs_audit=dict(seat_gateway_id=seat_g["id"] if seat_g else None,customs_routes=sum(r["pirate_customs_required"] for r in routes),
        southern_bypass_routes_withheld=bypass,missing_customs_routes_withheld=missing,closed_lane_active=bool(np.any(closure)),
        no_retained_route_crosses_southern_lane=True)
    print("CUSTOMS AUDIT:",sea.customs_audit,flush=True)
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
    core,risk=env.base.fields(pw,ph)
    void=env.void_mask(pw,ph)&~land
    smoke=np.zeros((ph,pw,4),np.float32);smoke[:,:,:3]=[.64,.23,.49]
    smoke[:,:,3]=np.maximum(.72*risk,.22*void)
    smoke[core,:3]=[.87,.23,.22];smoke[core,3]=.65
    road_col={"trade_road":("#fff0b0",1.5),"engineered_road":("#ffd69f",1.4),
       "market_road":("#f3cf8c",1.0),"farm_track":("#d9c5a0",.65),
       "forest_corridor":("#e0f3c8",.85),"mountain_track":("#ffa46b",1.0),
       "mining_track":("#d4d4c6",.85),"coastal_road":("#e9d199",1.2),"cove_path":("#e9d199",1.0)}
    sea_col={"protected_trade":("#ffcc7c",1.65),"trade":("#89eff5",1.2),
       "restricted":("#d6a6eb",1.2),"pilgrimage":("#dbbaff",1.05),"canal_passage":("#ff80d1",2.4),"canal_freight":("#ffd28d",2.5)}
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
            if s["kind"]=="pirate_seat":
                ax.scatter(u,v*aspect,s=85,marker="D",facecolor="#fff2cb",edgecolor="#c5a99b",linewidth=1.5,zorder=10)
                if not limits or (limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):
                    ax.annotate("Pirate Seat (J'Harras)",(u,v*aspect),xytext=(-7,14),textcoords="offset points",ha="right",color="white",fontsize=8,zorder=11,
                        arrowprops=dict(arrowstyle="-",color="#fff2cb",lw=.7))
                continue
            colour="#ffd0c2" if s["manual"] and not s["location_matches_planning_mask"] else "#fff2cb"
            ax.scatter(u,v*aspect,s=32 if r>=5 else 13 if r>=4 else 6 if r>=3 else 2.5,
                marker="D" if s["manual"] else "o",c=colour,linewidths=0,zorder=5)
            if s["manual"] or s["kind"] in ("pirate_seat","foreign_port","platform_hub","pilgrimage_complex","hidden_capital"):
                if limits and not (limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):continue
                ax.annotate(s["name"] if s["manual"] else s["kind"].replace("_"," ").title(),
                    (u,v*aspect),xytext=(4,4),textcoords="offset points",color="white",fontsize=7,zorder=7)
        if show_routes and show_sea:
            for g in gateways:
                u,v=g["approach_uv"];ax.scatter(u,v*aspect,s=10,marker="^",facecolors="none",edgecolors="#b1efff",linewidths=.7,zorder=5)
        for i,c in enumerate(env.vents,1):
            u,v=c["uv"]
            if limits and not(limits[0]<=u<=limits[1] and limits[2]<=v*aspect<=limits[3]):continue
            ax.scatter(u,v*aspect,s=28,marker="X",c="#ffb0a1",linewidths=0,zorder=6)
            ax.annotate(c["name"].replace("Smoke Circle","Circle"),(u,v*aspect),xytext=(4,-9),textcoords="offset points",color="#ffcfbd",fontsize=7,zorder=6)
        for f in features:
            if f["kind"]=="canal" and "points" in f:
                p=np.asarray(f.get("excavation_points",f["points"]));verified=f.get("status")=="proposed_navigable_cut_not_built"
                ax.plot(p[:,0],p[:,1]*aspect,c="#ff80d1",ls="--",lw=2.5,zorder=8)
                if verified:
                    ax.scatter(p[[0,-1],0],p[[0,-1],1]*aspect,c="#ff80d1",marker="s",s=30,zorder=9)
                    if limits:
                        for j,name in [(0,"West entrance"),(-1,"East entrance")]:
                            ax.annotate(name,(p[j,0],p[j,1]*aspect),xytext=(4,7),textcoords="offset points",color="white",fontsize=8,zorder=9)
        ax.set_xlim(limits[:2] if limits else (0,1))
        ax.set_ylim((limits[3],limits[2]) if limits else (aspect,0))
        ax.set_aspect("equal");ax.axis("off")
        ax.set_title(title,color="white")
        keys=[("#ffe1a0","Major roads","-"),("#d9c5a0","Minor roads","-"),("#ffa46b","Steep track / survey","-"),
              ("#89eff5","Trade / outward","-"),("#89eff5","Return sailing","--"),("#ffcc7c","Protected trade","-"),
              ("#ffd28d","Canal freight","-"),("#e36a62","Smoke cores","-"),("#79516f","Plume / Void Sea","-"),("#ff80d1","Proposed canal","--")]
        if not show_sea:keys=[k for k in keys if k[1] not in ("Trade / outward","Return sailing","Protected trade")]
        if show_sea and show_routes:keys.append(("#b1efff","Sea approach (not settlement)","-"))
        if show_steep:keys.append(("#ba5832","Steep terrain (10–30%+)","-"))
        if not show_routes:keys=[k for k in keys if k[1] in ("Smoke cores","Plume / Void Sea","Proposed canal")]
        ax.legend(handles=[Line2D([0],[0],color=c,lw=2,ls=ls,label=n) for c,n,ls in keys],
                  loc="upper center",bbox_to_anchor=(.5,-.02),ncol=5,fontsize=8)
        fig.savefig(filename,dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)
    draw("preview_settlements_terrain_v7.png","Pagurath — settlement terrain survey",show_routes=False)
    draw("preview_transport_world_v6.png","Pagurath — protected customs trade and verified coastal settlements")
    yy,xx=np.where(nation==8)
    if len(xx):
        limits=(max(0,xx.min()/w-.02),min(1,(xx.max()+1)/w+.02),
                max(0,yy.min()/h*aspect-.02),min(aspect,(yy.max()+1)/h*aspect+.02))
        draw("preview_transport_khordall_v6.png","Khordall — contour-following roads and settlements",limits,show_sea=False,show_steep=True)
    for f in features:
        if f.get("kind")!="canal" or not f.get("points"):continue
        p=np.asarray(f.get("excavation_points",f["points"]));a,b=np.mean(p,axis=0)
        margin=max(.022,float(np.ptp(p[:,0]))*.7,float(np.ptp(p[:,1]))*aspect*.7)
        limits=(a-margin,a+margin,b*aspect-margin,b*aspect+margin)
        draw("preview_khordall_canal_v6.png","Khordall — "+("shortest dry cut and navigable approaches" if f.get("status")=="proposed_navigable_cut_not_built" else "canal entrance unresolved"),limits,show_steep=True)
    yy,xx=np.where(nation==9)
    if len(xx):
        lim=(.225,.39,.53*aspect,.79*aspect)
        draw("preview_pirate_strait_v6.png","J'Harras — coastal settlements and compulsory customs harbour",lim)
    yy,xx=np.where(nation==11)
    if len(xx):
        limits=(max(0,xx.min()/w-.025),min(1,(xx.max()+1)/w+.075),
                max(0,yy.min()/h*aspect-.035),min(aspect,(yy.max()+1)/h*aspect+.015))
        draw("preview_tharras_v6.png","Tharras — coastal settlements, inland roads and smoke drift",limits)

    # Diagnostic with readable raster UV axes: if the canal does not
    # resolve, the GM can identify the intended actual water entrances.
    f=next((f for f in features if f.get("kind")=="canal" and f.get("points")),None)
    if f:
        ap=np.asarray(f.get("authored_points") or f["points"],float)
        centre=ap.mean(axis=0);du=.026;dv=.032
        x0=max(0,int((centre[0]-du)*w));x1=min(w,int((centre[0]+du)*w)+1)
        y0=max(0,int((centre[1]-dv)*h));y1=min(h,int((centre[1]+dv)*h)+1)
        ext=[x0/w,x1/w,y1/h,y0/h]
        fig,axs=plt.subplots(1,2,figsize=(14,7),facecolor="#20282b")
        elev=z[y0:y1,x0:x1]
        ax=axs[0];ax.set_title("Actual DEM (feet)",color="white")
        im=ax.imshow(elev,extent=ext,cmap="terrain",vmin=-300,vmax=1200,interpolation="nearest")
        ax.contour(np.linspace(ext[0],ext[1],elev.shape[1]),np.linspace(ext[3],ext[2],elev.shape[0]),elev,levels=[0],colors="#ffffff",linewidths=.7)
        cb=fig.colorbar(im,ax=ax,shrink=.75,label="Elevation (ft)");cb.ax.tick_params(colors="white");cb.ax.yaxis.label.set_color("white")
        ax=axs[1];ax.set_title("Political mask and intended cut",color="white")
        nn=nation[y0:y1,x0:x1];cols=palette[nn].copy();cols[nn==0]=[.13,.28,.34]
        ax.imshow(cols,extent=ext,interpolation="nearest")
        for ax in axs:
            ax.plot(ap[:,0],ap[:,1],"o--",color="#f857b5",lw=2,label="Original annotated canal")
            if f.get("status")=="proposed_navigable_cut_not_built":
                pp=np.asarray(f["points"]);ax.plot(pp[:,0],pp[:,1],color="#8bd6e5",lw=1.7,label="Water approaches + passage")
                cut=np.asarray(f.get("excavation_points",f["points"]))
                ax.plot(cut[:,0],cut[:,1],color="#fff08c",lw=3,label=f'Shortest dry cut: {f["estimated_dry_cut_mi"]:.2f} mi')
                ax.scatter(cut[[0,-1],0],cut[[0,-1],1],marker="s",c="#fff08c",s=35)
            ax.set_xlim(ext[:2]);ax.set_ylim(ext[2],ext[3]);ax.set_aspect(aspect)
            ax.set_xlabel("Raster U");ax.set_ylabel("Raster V");ax.legend(loc="lower left",fontsize=8)
            ax.tick_params(colors="white");ax.xaxis.label.set_color("white");ax.yaxis.label.set_color("white")
        fig.suptitle("Khordall canal — "+("minimum dry excavation between chosen bays" if f.get("status")=="proposed_navigable_cut_not_built" else "entrances need confirmation"),color="white",fontsize=16)
        fig.savefig("preview_khordall_canal_survey_v6.png",dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)
    # Weather alternatives shown on the same geographic frame. Only the
    # prevailing state is drawn on the main transport map. The five states
    # are design samples, not a calendar forecast or estimated probabilities.
    fig,axes=plt.subplots(2,3,figsize=(17,10),facecolor="#20282b")
    for ax,(name,state) in zip(axes.flat,env.states.items()):
        ax.imshow(base,extent=[0,1,aspect,0],interpolation="nearest")
        c,r=state.fields(pw,ph)
        sm=np.zeros((ph,pw,4),np.float32);sm[:,:,:3]=[.83,.30,.55];sm[:,:,3]=.85*r
        sm[c,:3]=[.92,.25,.21];sm[c,3]=.70
        ax.imshow(sm,extent=[0,1,aspect,0],interpolation="nearest",zorder=2)
        # All existing maritime routes lightly, routes requiring a weather
        # hold under this particular state highlighted in orange.
        collection(ax,routes,sea_col,("#76b9c4",.7),3,alpha=.35)
        caution=[row for row in routes if name in row.get("weather_caution_in",[]) and name not in row.get("weather_hold_in",[])]
        warm={k:("#f6d37a",1.1) for k in set(r["kind"] for r in caution)}
        collection(ax,caution,warm,("#f6d37a",1.1),3.5,alpha=.8)
        affected=[row for row in routes if name in row.get("weather_hold_in",[])]
        hot={k:("#ffac62",1.6) for k in set(r["kind"] for r in affected)}
        collection(ax,affected,hot,("#ffac62",1.6),4,alpha=.85)
        au,av=state.sample(wind_u,wind_v);strength=np.hypot(au,av)
        fac2=.028*np.clip(strength/state.wind_ref,.2,1.4)/np.maximum(strength,1e-8)
        mask=~wind_on_land
        ax.quiver(wind_u[mask],wind_v[mask]*aspect,(au*fac2)[mask],(av*fac2)[mask],
            angles="xy",scale_units="xy",scale=1,color="#d4e6e5",alpha=.48,width=.0024,headwidth=3.5,zorder=4.2)
        for vent in state.vents:
            u,v=vent["uv"]
            if .55<=u<=.93 and .09<=v<=.47:
                ax.scatter(u,v*aspect,s=28,marker="X",c="#ffb0a1",zorder=5)
                short="C3" if abs(u-.715)<.025 else "C4" if abs(u-.755)<.025 else vent["name"]
                ax.annotate(short,(u,v*aspect),xytext=(3,4),textcoords="offset points",color="#ffe6dc",fontsize=8,zorder=6)
        ax.set_xlim(.55,.93);ax.set_ylim(.47*aspect,.09*aspect);ax.set_aspect("equal");ax.axis("off")
        ax.set_title(name.replace("_"," ").title(),color="white",fontsize=11)
        del sm,c,r
    for ax in list(axes.flat)[len(env.states):]:ax.axis("off")
    fig.suptitle("Northern Smoke Circles — alternative weather states",color="white",fontsize=17)
    fig.legend(handles=[Line2D([0],[0],color="#76b9c4",lw=2,label="Planned routes"),
        Line2D([0],[0],color="#f6d37a",lw=2,label="Smoke caution"),
        Line2D([0],[0],color="#ffac62",lw=2,label="Route requiring weather hold"),
        Line2D([0],[0],color="#d15e91",lw=3,label="Smoke plume")],loc="lower center",ncol=3)
    fig.savefig("preview_northern_smoke_scenarios_v6.png",dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor());plt.close(fig)


def run(work_width):
    z,nation,hydro,peak,avg,fine_land,fine_block,nations,meta,width,height=load_terrain(work_width)
    if not Path(RULE_FILE).exists():
        defaults=dict(DEFAULT)
        if Path("world_transport_rules.json").exists():
            defaults["void_exclusion"]=read("world_transport_rules.json").get("void_exclusion",DEFAULT["void_exclusion"])
        write(RULE_FILE,defaults)
    cfg=read(RULE_FILE)
    if not Path(REFINEMENT_FILE).exists():
        settings=dict(REFINEMENTS)
        if Path("world_land_transport_refinements_v5.json").exists():
            settings.update(read("world_land_transport_refinements_v5.json"))
        elif Path("world_shipping_refinements_v4.json").exists():
            prev=read("world_shipping_refinements_v4.json")
            for k in ("saheer_max_coast_mi","saheer_max_elevation_ft","tharras_exposure_limit","tharras_wind_target_uv","tharras_wind_halfwidth_mi","northern_smoke_scenarios","canal_smooth_tolerance_mi"):
                if k in prev:settings[k]=prev[k]
        if not Path("world_land_transport_refinements_v5.json").exists() and Path("world_geography_refinements.json").exists():
            old_settings=read("world_geography_refinements.json")
            for k in ("saheer_max_coast_mi","saheer_max_elevation_ft","tharras_exposure_limit","tharras_wind_halfwidth_mi"):
                if k in old_settings:settings[k]=old_settings[k]
        write(REFINEMENT_FILE,settings)
    cfg["refinements"]={**REFINEMENTS,**read(REFINEMENT_FILE)}
    env=WeatherEnsemble(width,height,cfg,meta)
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
    previous=Path("world_civilisation_plan_v6.json")
    previous_summary=Path("world_settlement_summary_v6.json")
    if not previous.exists() or not previous_summary.exists():
        raise FileNotFoundError("Run stage 23 first; the current pass preserves its accepted settlement plan v6.")
    old_plan=read(previous)
    if abs(old_plan["world_width_mi"]-width)>.01 or abs(old_plan["world_height_mi"]-height)>.01:
        raise ValueError("Previous plan uses a different scale; confirm coordinates before preserving sites.")
    sites=old_plan["settlements"];counts=read(previous_summary)["rules"]
    print("Preserving accepted v6 settlement plan and checking Tharras/J'Harras.",flush=True)
    seat_audit=dict(old_plan.get("pirate_seat_audit",{}))
    # Recalculate exposure flags for preserved sites; do not shift their geography.
    for site in sites:
        u,v=site["uv"];x=min(w-1,int(u*w));y=min(h-1,int(v*h))
        site["smoke_exposure"]=round(float(risk[y,x]),3)
        if site["nation_id"]==11:site["smoke_shelter_required"]=bool(risk[y,x]>.20)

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
    plan=dict(version=7,pirate_seat_audit=seat_audit,coordinate_space="raster_uv",world_width_mi=width,world_height_mi=height,
        planning_width=w,planning_height=h,settlements=sites,terrain_features=landmarks.get("terrain_features",[]),
        roads=[],shipping_routes=[],status="terrain_and_smoke_screened_settlement_preview",smoke_zones_applied=True)
    print("Routing expanded contour-following land network and verifying coasts...",flush=True)
    issues=[]
    grid,groups,roads,styles,crossings,add_road,order=land_pass(z,hydro,nation,peak,avg,fine_land,sites,width,height,env,core,risk,issues)
    coast_audit=grid.coastal_audit
    final_seat=next((q for q in sites if q["kind"]=="pirate_seat"),None)
    if final_seat:
        seat_audit.update(status="verified_native_nation_9",new_uv=final_seat["uv"],coastal_land_verified=True)
    else:
        seat_audit.update(status="unresolved_no_valid_candidate")
        issues.append(dict(reason="pirate_seat_unresolved_on_selected_island"))
    for c in counts:
        if c["nation_id"] in (9,11):
            c["placed"]=sum(q["nation_id"]==c["nation_id"] and q["kind"]==c["kind"] for q in sites)
            c["shortfall"]=max(0,c["target"]-c["placed"])
    comparison["new"]=site_audit(sites)
    plan.update(settlements=sites,coastal_audit=coast_audit,pirate_seat_audit=seat_audit)
    write("world_settlement_summary_v7.json",dict(total_sites=len(sites),rules=counts,coastal_audit=coast_audit,
          shortfall=sum(q["shortfall"] for q in counts),slope_comparison=comparison))
    gateways,routes,masks,sea_land,sea_hazard,sea_risk,sea,canal_audit=sea_pass(z,hydro,nation,fine_block,sites,grid,groups,add_road,width,height,transport,env,issues,plan["terrain_features"])
    for f in plan["terrain_features"]:
        if f.get("kind")=="canal":f.update(canal_audit)
    # Flag land corridors crossing the future cut. They are not automatically
    # treated as bridges or deleted from the current terrain.
    if "points" in canal_audit:
        cutline=np.array(canal_audit.get("excavation_points",canal_audit["points"]))*[width,height]
        def cross(v,w):return v[...,0]*w[...,1]-v[...,1]*w[...,0]
        for road in roads:
            pts=np.array(road["points"])*[width,height]
            u=pts[:-1];v=pts[1:];e=v-u
            for a,b in zip(cutline,cutline[1:]):
                d=b-a;den=cross(e,d);ok=np.abs(den)>1e-9
                t=np.divide(cross(a-u,d),den,out=np.zeros_like(den),where=ok)
                q=np.divide(cross(a-u,e),den,out=np.zeros_like(den),where=ok)
                hits=np.flatnonzero(ok&(t>=0)&(t<=1)&(q>=0)&(q<=1))
                if len(hits):
                    k=int(hits[0]);road["future_canal_crossing_needs_bridge"]=True
                    issues.append(dict(reason="future_canal_road_crossing_needs_bridge",road_id=road["id"],uv=((u[k]+t[k]*e[k])/[width,height]).tolist()))
                    break
    write("world_civilisation_plan_v7.json",plan)
    write("world_canal_survey_v6.json",canal_audit)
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
    write("wind_field_planning_v6.json",dict(coordinate_space=cfg["wind_coordinate_space"],vx=a.tolist(),vy=b.tolist(),status="original_prevailing_field_not_live_override"))

    print("Combining overlapping road edges...",flush=True)
    segments=merge_edges(grid,styles)
    old_network=read("world_transport_plan_v5.json") if Path("world_transport_plan_v5.json").exists() else {}
    previous_segments=old_network.get("road_segments",[])
    road_audit=dict(prior_unique_mi=round(sum(path_length(r["points"],width,height) for r in previous_segments),2) if previous_segments else None,
        new_unique_mi=round(sum(path_length(r["points"],width,height) for r in segments),2),
        secondary_links=sum(r.get("network_role")=="secondary_connection" for r in roads),
        road_components=len(groups),sites_with_no_other_site_on_component=sum(len(ms)==1 for ms in groups.values()),
        mountain_tracks=sum(r["kind"]=="mountain_track" for r in roads))
    print("ROAD AUDIT:",road_audit,flush=True)
    bridges=[dict(uv=grid.uv(n),road_ids=sorted(set(ids)),status="potential_river_crossing_needs_survey") for n,ids in crossings.items()]
    result=dict(version=6,road_audit=road_audit,coastal_audit=coast_audit,customs_audit=sea.customs_audit,pirate_seat_audit=seat_audit,weather_scenarios=list(env.states),smoke_scenario_plumes={k:v.plumes for k,v in env.states.items()},canal_survey=canal_audit,coordinate_space="raster_uv",world_width_mi=width,world_height_mi=height,
        status="terrain_and_wind_transport_preview_only",settlements=sites,terrain_features=plan["terrain_features"],
        roads=roads,road_segments=segments,gateways=gateways,shipping_routes=routes,bridge_candidates=bridges,
        exclusions=masks,smoke_plumes=env.plumes,issues=issues,wind_applied=True,smoke_zones_applied=True,
        wind_units="relative scene vector motion, not knots",route_cost_units="relative weighted miles, not travel time",
        needs_survey=["canal entrances and cutting","local road alignment and river crossings",
                      "harbour approaches","forest elevated walkways","Nori platforms","smoke extent and seasonal conditions"])
    write("world_transport_plan_v6.json",result)
    write("world_transport_summary_v6.json",dict(road_audit=road_audit,coastal_audit=coast_audit,customs_audit=sea.customs_audit,settlements=len(sites),roads=len(roads),unique_road_segments=len(segments),
        gateways=len(gateways),shipping_routes=len(routes),potential_river_crossings=len(bridges),issue_count=len(issues),
        max_road_grade_pct=max([r["max_grid_grade_pct"] for r in roads],default=0),
        smoke_centres=env.vents,pirate_seat_audit=seat_audit,weather_scenarios=list(env.states),
        weather_hold_routes=sum(bool(r["weather_hold_in"]) for r in routes),
        weather_caution_routes=sum(bool(r["weather_caution_in"]) for r in routes),canal_survey=canal_audit,site_slope_comparison=comparison,issues=issues,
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
