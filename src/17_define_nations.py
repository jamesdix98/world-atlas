import json, base64, zlib
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

WORLD_WIDTH_MI = 155.15
MAX_MATCH_MI = 2.5
# Adjust only after reviewing the preview. These are raster UV offsets.
REFERENCE_SHIFT = (0.0, 0.0)

# Country ID, name, preview colour, settlement pattern, transport pattern.
NATIONS = [
    (1, 'Salt Plains', '#c9cdcc', 'mining_outposts', 'industrial_roads'),
    (2, "Watcher's Hallow", '#939678', 'pilgrimage', 'bridges'),
    (3, 'Mpingo', '#df75aa', 'tree_settlements', 'walkways_ferries'),
    (4, 'Padauk', '#f5adc3', 'tree_settlements', 'walkways_ferries'),
    (5, 'Amaranth', '#b45291', 'tree_settlements', 'walkways_ferries'),
    (6, 'Avodire', '#fad2e5', 'tree_settlements', 'walkways_ferries'),
    (7, 'Brythos Empire', '#fc6932', 'industrial_urban', 'engineered_roads_ports'),
    (8, 'Khordall', '#fac859', 'dense_agricultural', 'rural_roads_canal'),
    (9, "J'Harras", '#9e827b', 'pirate_coves', 'sea_lanes_paths'),
    (10, 'Nori', '#058ff2', 'offshore_platforms', 'boardwalks_ferries'),
    (11, 'Tharras', '#47c677', 'wind_powered_ports', 'sheltered_roads_shipping'),
    (12, 'The Deadlands', '#ff5b52', 'restricted_military', 'restricted'),
    (13, 'Saheer territory (unnamed)', '#393733', 'volcanic', 'roads_ceremonial_paths'),
    (14, 'Terras Wasteland', '#a782b5', 'none_known', 'none_known')
]

# Compressed 256 x 181 country ID reference grid extracted from the
# user's full coloured map. This is data, not executable code.
REFERENCE = '''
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
'''

# Approximate authored landmarks digitised from the supplied maps.
# These are candidates only. No terrain edits or Foundry documents.
LANDMARKS = {
    'coordinate_space': 'raster_uv',
    'status': 'approximate_needs_review',
    'settlements': [
        {'name':'Upper Brythos','nation_id':7,'kind':'platform_city',
         'uv':[0.292,0.456]},
        {'name':'Khordall canal capital','nation_id':8,'kind':'canal_city',
         'uv':[0.1824,0.6567]}
    ],
    'terrain_features': [
        {'name':'Khordall canal','kind':'canal',
         'points':[[0.1803,0.6582],[0.1845,0.6552]],
         'status':'approximate_confirm_entrances'},
        {'name':'Brythos obsidian mining island','kind':'mine',
         'uv':[0.367,0.398]},
        {'name':'Void Sea','kind':'forbidden_trade_region',
         'uv':[0.5,0.5], 'status':'extent_not_defined'}
    ]
}


def read_elevation():
    if Path('elevation_grid.bin').exists() and Path('elevation_meta.json').exists():
        m=json.loads(Path('elevation_meta.json').read_text())
        w,h=int(m['cols']),int(m['rows'])
        z=np.fromfile('elevation_grid.bin',dtype='<i2')
        if z.size!=w*h:
            raise ValueError('Elevation bin size does not match metadata')
        return z.reshape(h,w)
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open('elevation_5ft.tif') as src:
        w=min(2048,src.width)
        h=round(src.height*w/src.width)
        return src.read(1,out_shape=(h,w),resampling=Resampling.bilinear,
                        masked=True).astype(np.float32).filled(-10000)


def classify(z):
    h,w=z.shape
    ref=np.frombuffer(zlib.decompress(base64.b64decode(REFERENCE)),dtype=np.uint8).reshape(181,256)
    # Nearest labelled reference pixel with cylindrical horizontal wrapping.
    tiled=np.tile(ref,(1,3))
    dist,ind=distance_transform_edt(tiled==0,
        sampling=(WORLD_WIDTH_MI*h/w/181,WORLD_WIDTH_MI/256),
        return_indices=True)
    nearest=tiled[tuple(ind)][:,256:512]
    dist=dist[:,256:512]
    ux=((np.arange(w)+.5)/w-REFERENCE_SHIFT[0])%1
    vy=np.clip((np.arange(h)+.5)/h-REFERENCE_SHIFT[1],0,1-1e-9)
    xx=np.minimum((ux*256).astype(int),255)
    yy=np.minimum((vy*181).astype(int),180)
    candidate=nearest[np.ix_(yy,xx)]
    d=dist[np.ix_(yy,xx)]
    land=np.isfinite(z)&(z>0)
    mask=np.zeros((h,w),dtype=np.uint8)
    mask[land]=candidate[land]
    mask[land & (d>MAX_MATCH_MI)]=255
    return mask


def write_once(path,data):
    p=Path(path)
    if p.exists():
        print('Preserving existing',path)
    else:
        p.write_text(json.dumps(data,indent=2)+'\n')


def main():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap, BoundaryNorm
    print('Loading your actual terrain...',flush=True)
    z=read_elevation()
    h,w=z.shape
    mask=classify(z)
    np.save('world_nation_mask.npy',mask)
    rules={'version':1,'nations':[
        {'id':i,'name':name,'colour':colour,'settlement_pattern':type_,
         'transport_pattern':roads}
        for i,name,colour,type_,roads in NATIONS]}
    write_once('world_nations.json',rules)
    write_once('world_landmarks_proposed.json',LANDMARKS)
    pitch=WORLD_WIDTH_MI/w
    areas={name:round(float(np.count_nonzero(mask==i)*pitch*pitch),2)
           for i,name,*_ in NATIONS}
    areas['Unassigned']=round(float(np.count_nonzero(mask==255)*pitch*pitch),2)
    Path('world_nation_meta.json').write_text(json.dumps({
        'rows':h,'cols':w,'coordinate_space':'raster_uv',
        'world_width_mi':WORLD_WIDTH_MI,'world_height_mi':WORLD_WIDTH_MI*h/w,
        'unassigned_id':255,'ocean_id':0,'approximate_reference':True,
        'land_area_mi2':areas},indent=2)+'\n')
    # Show actual DEM coastline, coloured by nation, with unresolved land in bright green.
    display=mask.copy();display[display==255]=15
    colors=['#244550']+[row[2] for row in NATIONS]+['#eaff00']
    cmap=ListedColormap(colors)
    fig,ax=plt.subplots(figsize=(16,11))
    ax.imshow(display,cmap=cmap,interpolation='nearest',vmin=0,vmax=15,
              extent=[0,1,h/w,0])
    # Provisional anchor markers for positional review.
    for s in LANDMARKS['settlements']:
        u,v=s['uv'];ax.scatter(u,v*h/w,marker='D',s=26,c='white',edgecolors='black',zorder=5)
        ax.annotate(s['name'],(u,v*h/w),xytext=(5,5),textcoords='offset points',
                    color='white',fontsize=8,zorder=6)
    points=np.array(LANDMARKS['terrain_features'][0]['points'])
    ax.plot(points[:,0],points[:,1]*h/w,color='#000000',linewidth=2,zorder=6)
    ax.axis('off')
    handles=[Patch(facecolor=colour,label=f'{name} ({areas[name]:.1f} mi²)') for _,name,colour,*_ in NATIONS]
    handles.append(Patch(facecolor='#eaff00',label=f'Unassigned ({areas["Unassigned"]:.1f} mi²)'))
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.01),ncol=3,fontsize=8,frameon=False)
    ax.set_title('Pagurath — provisional political territories on actual terrain')
    fig.savefig('preview_nations.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    for name,area in areas.items():print(f'{name}: {area:.2f} square miles')
    print('Done. Inspect preview_nations.png. Existing terrain and Foundry unchanged.')

if __name__=='__main__':main()
