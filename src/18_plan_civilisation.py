"""Pagurath: nation-aware settlement preview. Does not modify terrain or Foundry."""
from pathlib import Path
import json, math
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter
from PIL import Image

SEED = 1644
WORK_WIDTH = 1536

# Each rule uses sites per square mile, minimum/maximum counts, and the
# radius (miles) kept clear for later smaller sites. These are design knobs,
# not population estimates. Modes choose the relevant terrain suitability.
def rule(kind, density, minimum, maximum, spacing, radius, mode, size):
    return dict(kind=kind, per_mi2=density, min=minimum, max=maximum,
                spacing_mi=spacing, footprint_radius_mi=radius, mode=mode, size_class=size)

RULES = {
    1: [rule('salt_export_port',.003,2,4,5,.25,'port','outpost'),
        rule('salt_mine_camp',.014,4,13,3,.15,'salt','outpost')],
    2: [rule('pilgrimage_complex',0,1,1,.2,.1,'monument','landmark')],
    3: [rule('tree_city',.02,1,1,1.4,.30,'tree','city'),rule('timber_harbour',.045,1,2,.8,.14,'port','port'),rule('tree_community',.25,2,9,.85,.12,'tree','village')],
    4: [rule('tree_city',.02,1,1,1.2,.25,'tree','city'),rule('timber_harbour',.045,1,1,.7,.12,'port','port'),rule('tree_community',.25,2,6,.7,.1,'tree','village')],
    5: [rule('tree_city',.018,1,3,2.1,.32,'tree','city'),rule('timber_harbour',.035,2,5,1.3,.16,'port','port'),rule('tree_community',.22,8,35,.9,.12,'tree','village')],
    6: [rule('tree_city',.018,1,3,2.1,.32,'tree','city'),rule('timber_harbour',.035,2,6,1.3,.16,'port','port'),rule('tree_community',.22,8,40,.9,.12,'tree','village')],
    7: [rule('naval_port',.05,2,4,1.7,.25,'port','town'),rule('industrial_town',.07,2,6,1.35,.23,'town','town'),rule('workshop_settlement',.13,4,10,.8,.12,'town','village'),rule('fishing_village',.12,3,9,.6,.08,'port','village')],
    8: [rule('export_port',.018,4,10,2.6,.30,'port','town'),rule('market_town',.042,8,24,1.65,.20,'town','town'),rule('crofter_village',.20,35,105,.85,.09,'farm','village'),rule('farmstead',.36,60,190,.43,.035,'farm','farmstead')],
    9: [rule('pirate_seat',0,1,1,1.3,.26,'pirate_nw','town'),rule('pirate_harbour',.11,4,9,1.15,.15,'cove','port'),rule('crew_cove',.32,8,24,.65,.08,'cove','village'),rule('hidden_anchorage',.16,4,15,.48,.04,'cove','outpost')],
    10: [rule('platform_hub',0,1,1,.7,.20,'platform','town'),rule('platform_community',.70,3,8,.36,.09,'platform','village')],
    11: [rule('wind_trade_port',.07,3,8,1.5,.22,'port','town'),rule('fishing_village',.24,8,25,.72,.08,'cove','village'),rule('wind_workshop',.12,3,14,.6,.07,'wind','outpost')],
    12: [rule('foreign_port',0,1,1,1.4,.18,'port','restricted_port'),rule('undead_fortress',.015,2,4,2,.17,'monument','restricted_landmark')],
    13: [rule('saheer_port',.04,1,3,1.6,.20,'port','town'),rule('basalt_town',.045,1,4,1.2,.18,'town','town'),rule('volcanic_community',.15,4,12,.8,.09,'tree','village'),rule('ancestral_shore',.055,2,5,.65,.07,'cove','landmark')],
    14: [],
}


def read_json(path, default=None):
    p=Path(path)
    if not p.exists():
        if default is not None: return default
        raise FileNotFoundError(path)
    return json.loads(p.read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def resize(a, w, h, mode=Image.Resampling.NEAREST):
    return np.asarray(Image.fromarray(a).resize((w,h),mode)).copy()


def load():
    import rasterio
    from rasterio.enums import Resampling
    nations=read_json('world_nations.json')['nations']
    meta=read_json('world_nation_meta.json')
    nation0=np.load('world_nation_mask.npy',allow_pickle=False)
    if nation0.ndim!=2 or nation0.shape!=(int(meta['rows']),int(meta['cols'])):
        raise ValueError('Nation mask and metadata shape mismatch')
    H,W=nation0.shape; w=min(WORK_WIDTH,W); h=max(1,round(H*w/W))
    nation=resize(nation0.astype(np.uint8),w,h)
    if Path('elevation_grid.bin').exists() and Path('elevation_meta.json').exists():
        em=read_json('elevation_meta.json'); shape=(int(em['rows']),int(em['cols']))
        z0=np.fromfile('elevation_grid.bin',dtype='<i2')
        if z0.size!=shape[0]*shape[1]: raise ValueError('Elevation binary size mismatch')
        z=resize(z0.reshape(shape).astype(np.float32),w,h,Image.Resampling.BILINEAR)
    else:
        with rasterio.open('elevation_5ft.tif') as src:
            z=src.read(1,out_shape=(h,w),resampling=Resampling.bilinear,masked=True).astype(np.float32).filled(-10000)
    hydro=np.zeros((h,w),np.uint8)
    if Path('hydro_mask.tif').exists():
        with rasterio.open('hydro_mask.tif') as src: raw=src.read(1)
        for code in (1,2):
            # Box coverage in a byte mask retains small streams without Rasterio max-resampling.
            hydro[resize((raw==code).astype(np.uint8)*255,w,h,Image.Resampling.BOX)>0]=code
        del raw
    else: print('Warning: no hydro_mask.tif; freshwater preference disabled')
    width=float(meta['world_width_mi']); height=float(meta.get('world_height_mi',width*H/W))
    return z,hydro,nation,nations,meta,width,height


def plan(z, hydro, nation, nations, width, height, rules, landmarks, area_meta=None, smoke_zones=None):
    h,w=z.shape; dx,dy=width/w,height/h
    cells_area=dx*dy
    land=np.isfinite(z)&(z>0)&(nation>0)&(nation!=255)&(hydro!=2)
    sea=np.isfinite(z)&(z<=0)&(hydro!=2)
    water=hydro>0
    def distance(mask):
        if not mask.any(): return np.full(z.shape,np.inf,dtype=np.float32)
        a=np.tile(~mask,(1,3)); d=distance_transform_edt(a,sampling=(dy,dx))
        return d[:,w:2*w].astype(np.float32).copy()
    # Coast and terrain grade in real world units; no ocean depth bleeding into slopes.
    weight=gaussian_filter(land.astype(np.float32),1,mode=('nearest','wrap'))
    zz=gaussian_filter(np.where(land,z,0),1,mode=('nearest','wrap'))/np.maximum(weight,1e-6)
    gy=np.gradient(zz,axis=0)/(dy*5280)
    gx=(np.roll(zz,-1,axis=1)-np.roll(zz,1,axis=1))/(2*dx*5280)
    grade=np.hypot(gx,gy)*100
    coast=distance(sea); freshwater=distance(water & (land | (hydro==2)))
    cover=uniform_filter(land.astype(np.float32),size=7,mode=('nearest','wrap'))
    flat=np.exp(-(grade/14)**2); river=np.exp(-freshwater/.85)
    close=np.exp(-((coast-.20)/.5)**2)
    shallow=np.exp(-np.maximum(-z,0)/180)
    rng=np.random.default_rng(SEED); noise=rng.random(z.shape,dtype=np.float32)*.075
    # Optional authored smoke exclusion circles (raster UV, miles). No inferred radius.
    safe=np.ones((h,w),bool)
    Y,X=np.ogrid[:h,:w]
    for zone in smoke_zones or []:
        u,v=map(float,zone['uv']); radius=float(zone['radius_mi'])
        a=np.abs((X+.5)/w-u); a=np.minimum(a,1-a)*width
        b=((Y+.5)/h-v)*height
        safe &= a*a+b*b>=radius*radius
    scores={
      'port': .55*close+.25*flat+.12*cover+.08*river+noise,
      'cove': .57*close+.25*cover+.13*flat+.05*river+noise,
      'town': .52*flat+.25*river+.23*cover+noise,
      'farm': .49*flat+.33*river+.18*cover+noise,
      'tree': .20*flat+.32*river+.40*cover+.08*close+noise,
      'salt': .43*flat+.37*np.exp(-coast/2)+.20*cover+noise,
      'monument': .22*flat+.48*cover+.30*close+noise,
      'wind': .45*close+.30*cover+.25*flat+noise,
      'platform': .42*shallow+.32*cover+.26*np.exp(-distance(nation==10)/.35)+noise,
    }
    port_valid=land & ~water & (coast<=.85)&(grade<=25)
    valid={
      'port':port_valid,'cove':land&~water&(coast<=.65)&(grade<=38),
      'town':land&~water&(grade<=24),'farm':land&~water&(grade<=18),
      'tree':land&~water&(grade<=40),'salt':land&~water&(grade<=22),
      'monument':land&~water,'wind':land&~water&(grade<=30),
      'platform':sea&(nation==0)&(distance(nation==10)<=.65)&(z>=-350)&(cover>.06),
    }
    # All candidate masks are restricted to the respective nation, except Nori's
    # deliberate water platform sites. No algorithmic placement on unassigned land.
    sites=[]; summary=[]; occupied=np.zeros((h,w),bool)
    names={int(n['id']):n['name'] for n in nations}
    by_name_area=area_meta or {}
    def reserve(y,x,r):
        rx=math.ceil(r/dx); ry=math.ceil(r/dy)
        ys=np.arange(max(0,y-ry),min(h,y+ry+1)); xs=np.arange(x-rx,x+rx+1)
        zone=((ys[:,None]-y)*dy)**2+((xs[None,:]-x)*dx)**2 < r*r
        occupied[np.ix_(ys,xs%w)] |= zone
    def add(nid,kind,size,y,x,radius,spacing,manual=False,label=None,uv=None):
        u,v=uv if uv is not None else ((x+.5)/w,(y+.5)/h)
        valid_location=(sea[y,x] if nid==10 else (land[y,x] and nation[y,x]==nid))
        rec=dict(id=(f'manual-{kind}-{nid}-{len(sites)+1}' if manual else f'n{nid}-{kind}-{x}-{y}'),
                 name=label or f'{names[nid]} — {kind.replace("_"," ").title()} {1+sum(s["nation_id"]==nid and s["kind"]==kind for s in sites):02d}',
                 nation_id=nid,nation=names[nid],kind=kind,size_class=size,manual=manual,
                 uv=[round(float(u),7),round(float(v),7)],footprint_radius_mi=radius,
                 elevation_ft=round(float(z[y,x]),1),grade_pct=None if sea[y,x] else round(float(grade[y,x]),1),
                 status='authored_approximate' if manual else 'provisional_site',
                 location_matches_planning_mask=bool(valid_location),
                 needs_local_survey=True,
                 restricted=(nid==12),offshore=bool(sea[y,x]))
        sites.append(rec);reserve(y,x,spacing)
    # Preserve exact authored UV data; city terrain/docks/canal remain unbuilt.
    for a in landmarks.get('settlements',[]):
        nid=int(a['nation_id']);u,v=map(float,a['uv'])
        if nid not in names or not(0<=u<1 and 0<=v<=1): raise ValueError('Invalid authored settlement: '+a['name'])
        x=min(w-1,int(u*w));y=min(h-1,int(v*h))
        add(nid,a['kind'],'capital',y,x,.65,1.65,True,a['name'],[u,v])
    for a in landmarks.get('terrain_features',[]):
        if a.get('kind')=='mine' and 'uv' in a:
            u,v=map(float,a['uv']);x=min(w-1,int(u*w));y=min(h-1,int(v*h))
            add(int(a.get('nation_id',7)),'obsidian_mine','industrial_landmark',y,x,.14,.55,True,a['name'],[u,v])
    for nid,name in names.items():
        region=nation==nid;area=float(by_name_area.get(name,np.count_nonzero(region)*cells_area))
        region_cover=uniform_filter((region & land).astype(np.float32),size=9,mode=('nearest','wrap'))
        print(f'Planning {name} ({area:.1f} mi²)...',flush=True)
        for r in rules.get(str(nid),rules.get(nid,[])):
            kind=r['kind'];mode=r['mode']
            target=min(int(r['max']),max(int(r['min']),int(math.floor(area*float(r['per_mi2'])+.5))))
            if target<=0: continue
            score=scores['cove'] if mode=='pirate_nw' else scores[mode]
            allowed=(valid['cove'] if mode=='pirate_nw' else valid[mode])&safe
            if mode!='platform':
                allowed=allowed&region
                if r['size_class'] in ('city','town'):
                    allowed &= region_cover >= .23
                if mode=='pirate_nw':
                    allowed &= region_cover >= .35
            if mode=='pirate_nw' and region.any():
                ys,xs=np.where(region); northwest=(1-(Y-ys.min())/max(1,ys.max()-ys.min()))*.65+(1-(X-xs.min())/max(1,xs.max()-xs.min()))*.35
                score=score+.70*northwest
            idx=np.flatnonzero(allowed.ravel());idx=idx[np.argsort(score.ravel()[idx],kind='stable')[::-1]]
            placed=0
            for k in idx:
                y,x=divmod(int(k),w)
                if occupied[y,x]:continue
                add(nid,kind,r['size_class'],y,x,float(r['footprint_radius_mi']),float(r['spacing_mi']))
                placed+=1
                if placed>=target:break
            summary.append(dict(nation_id=nid,nation=name,kind=kind,target=target,placed=placed,shortfall=target-placed))
    return sites,summary


def render(nation,nations,sites,width,height):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    # Muted territory colours retain nation readability while markers stand out.
    palette=np.zeros((256,3),np.float32);palette[:]=to_rgb('#273e46')
    palette[255]=to_rgb('#eaff00')
    for n in nations:
        rgb=np.array(to_rgb(n['colour']));palette[int(n['id'])]=rgb*.70+np.array([.15,.19,.19])*.30
    markers={
      'capital':('D',62,'#fff1c0'),'city':('s',34,'#f8ce81'),'town':('o',22,'#ffdba0'),
      'port':('^',24,'#83dcf1'),'village':('o',9,'#ffeecc'),'farmstead':('.',6,'#efce91'),
      'outpost':('x',13,'#f4dab0'),'landmark':('P',28,'#e4d9ff'),
      'restricted_port':('^',27,'#d6c3e3'),'restricted_landmark':('P',20,'#d6c3e3'),
      'industrial_landmark':('P',32,'#ffc56e')}
    def draw(path,limits=None):
        fig,ax=plt.subplots(figsize=(17,11),facecolor='#20282b')
        ax.imshow(palette[nation],extent=[0,1,height/width,0],interpolation='nearest')
        for size,(m,s,c) in markers.items():
            subset=[r for r in sites if r['size_class']==size]
            if not subset:continue
            p=np.array([r['uv'] for r in subset]);ax.scatter(p[:,0],p[:,1]*height/width,marker=m,s=s,c=c,linewidths=.5,edgecolors=None if m in ('.','x') else '#38352f',zorder=3)
        for r in sites:
            if r['manual'] or r['kind'] in ('pirate_seat','platform_hub','pilgrimage_complex','foreign_port'):
                u,v=r['uv'];y=v*height/width
                if limits and not (limits[0]<=u<=limits[1] and limits[2]<=y<=limits[3]):continue
                name=r['name'] if r['manual'] else r['kind'].replace('_',' ').title()
                ax.annotate(name,(u,y),xytext=(4,4),textcoords='offset points',fontsize=7,color='white',zorder=4)
        ax.set_xlim(limits[:2] if limits else (0,1));ax.set_ylim((limits[3],limits[2]) if limits else (height/width,0));ax.set_aspect('equal');ax.axis('off')
        legends=[Line2D([0],[0],marker=m,color='none',markerfacecolor=c,markeredgecolor=c,markersize=6,label=size.replace('_',' ').title()) for size,(m,s,c) in markers.items() if any(r['size_class']==size for r in sites)]
        ax.legend(handles=legends,loc='upper center',bbox_to_anchor=(.5,-.02),ncol=4,fontsize=8,frameon=True)
        ax.set_title('Pagurath — provisional national settlement plan',color='white')
        fig.savefig(path,dpi=150,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
    draw('preview_civilisation_v2.png')
    yy,xx=np.where(nation==8)
    if len(xx):
        h,w=nation.shape;draw('preview_khordall_settlements.png',(max(0,xx.min()/w-.025),min(1,(xx.max()+1)/w+.025),max(0,yy.min()/h*height/width-.02),min(height/width,(yy.max()+1)/h*height/width+.02)))


def main():
    z,hydro,nation,nations,meta,width,height=load()
    rule_file=Path('world_settlement_rules.json')
    if not rule_file.exists():write_json(rule_file,{'version':1,'notes':'Provisional density targets, adjustable after reviewing previews. Spacing and footprints are miles.','rules':RULES})
    rules=read_json(rule_file)['rules']
    # Explicitly use approved provisional landmark locations; a later authored file may override them.
    landmarks=read_json('world_landmarks_proposed.json')
    smoke=read_json('world_smoke_zones.json',{})
    if smoke and smoke.get('coordinate_space')!='raster_uv':raise ValueError('world_smoke_zones.json must specify raster_uv coordinates')
    sites,summary=plan(z,hydro,nation,nations,width,height,rules,landmarks,meta.get('land_area_mi2'),smoke.get('zones',[]))
    write_json('world_civilisation_plan_v2.json',dict(version=2,coordinate_space='raster_uv',world_width_mi=width,world_height_mi=height,planning_width=z.shape[1],planning_height=z.shape[0],settlements=sites,terrain_features=landmarks.get('terrain_features',[]),roads=[],shipping_routes=[],status='settlement_preview_only',smoke_zones_applied=bool(smoke.get('zones'))))
    write_json('world_settlement_summary.json',dict(total_sites=len(sites),manual_sites=sum(s['manual'] for s in sites),rules=summary))
    render(nation,nations,sites,width,height)
    for n in nations:
        group=[s for s in sites if s['nation_id']==n['id']];print(f"{n['name']}: {len(group)} sites")
    print(f'Done: {len(sites)} sites, {sum(s["shortfall"] for s in summary)} unfilled target slots. Existing assets unchanged.')

if __name__=='__main__':main()
