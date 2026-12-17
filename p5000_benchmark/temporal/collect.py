"""Download aligned optical/SAR time series from Planetary Computer STAC.

Run from the repository root: python -m p5000_benchmark.temporal.collect
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform, transform_bounds

STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
BANDS = ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12')
# Geographically disjoint pilot areas. Coordinates are AOI centers (lon, lat).
AREAS = [
    ('telangana_fields',78.25,17.75,'train'), ('punjab_fields',75.50,30.75,'train'),
    ('assam_floodplain',92.78,26.25,'train'), ('maharashtra_fields',76.77,19.12,'train'),
    ('chennai_coast',80.20,12.80,'train'), ('western_ghats',75.72,12.42,'train'),
    ('gujarat_drylands',71.82,23.55,'train'), ('odisha_fields',85.70,20.15,'train'),
    ('madhya_pradesh_fields',77.95,22.75,'train'), ('rajasthan_drylands',73.02,26.28,'train'),
    ('up_gangetic',80.95,26.85,'train'), ('andhra_coast',81.78,16.95,'train'),
    ('chhattisgarh_forest',82.15,21.25,'train'), ('tamilnadu_delta',79.13,10.78,'train'),
    ('bihar_fields',85.15,25.83,'val'), ('kerala_coast',76.34,10.33,'val'),
    ('haryana_fields',76.60,29.15,'val'), ('jharkhand_plateau',85.32,23.35,'val'),
    ('karnataka_fields',76.01,15.38,'test'), ('west_bengal_fields',87.90,23.34,'test'),
    ('odisha_delta_test',86.35,20.45,'test'), ('gujarat_coast_test',70.45,21.52,'test'),
    ('tripura_monsoon_train',91.28,23.83,'train'), ('mizoram_hills_train',92.72,23.73,'train'),
    ('nagaland_monsoon_train',94.11,25.67,'train'), ('goa_coast_train',73.95,15.35,'train'),
    ('uttarakhand_foothills_train',79.52,29.22,'train'), ('sikkim_monsoon_train',88.61,27.33,'train'),
    ('vidarbha_monsoon_train',79.09,21.14,'train'), ('konaseema_delta_train',82.00,16.58,'train'),
]


def dt(item):
    return datetime.fromisoformat(item.properties['datetime'].replace('Z','+00:00'))


def grid(lon, lat, size):
    crs = rasterio.crs.CRS.from_epsg((32600 if lat >= 0 else 32700) + int((lon+180)//6)+1)
    x, y = transform('EPSG:4326',crs,[lon],[lat]); x,y=x[0],y[0]
    left, top = x-size*5, y+size*5
    affine = from_origin(left,top,10,10)
    bbox = transform_bounds(crs,'EPSG:4326',left,top-size*10,left+size*10,top)
    return crs,affine,bbox


def read_asset(asset, crs, affine, size, categorical=False):
    dst=np.full((size,size),np.nan,np.float32)
    with rasterio.open(asset.href) as src:
        reproject(rasterio.band(src,1),dst,src_crs=src.crs,src_transform=src.transform,
                  src_nodata=src.nodata if src.nodata is not None else (0 if not categorical else None),
                  dst_crs=crs,dst_transform=affine,dst_nodata=np.nan,
                  resampling=Resampling.nearest if categorical else Resampling.bilinear)
        scale,offset=src.scales[0],src.offsets[0]
    meta=(asset.extra_fields.get('raster:bands') or [{}])[0]
    return dst,meta.get('scale',scale),meta.get('offset',offset)


def reflectance_calibration(item, band, scale, offset, dn_offset=None):
    """Use the band metadata or the Planetary Computer product baseline."""
    if scale != 1 or offset != 0:
        return scale, offset
    if dn_offset is None:
        baseline = item.properties.get('s2:processing_baseline')
        try:
            baseline_number = float(baseline)
            if not np.isfinite(baseline_number) or baseline_number <= 0:
                raise ValueError('Invalid processing baseline')
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{item.id}/{band}: missing band calibration and valid s2:processing_baseline') from exc
        # Planetary Computer preserves the original DN. Sentinel-2 L2A
        # processing baseline 04.00 introduced the -1000 DN offset.
        dn_offset = -1000 if baseline_number >= 4 else 0
    return .0001, dn_offset / 10000


def optical(item, crs, affine, size, dn_offset=None):
    scl,_,_=read_asset(item.assets['SCL'],crs,affine,size,True)
    clear=np.isin(scl,[4,5,6]); cloudy=np.isin(scl,[3,8,9,10])
    arrays=[]; corrections={}
    for name in BANDS:
        arr,scale,offset=read_asset(item.assets[name],crs,affine,size)
        scale,offset=reflectance_calibration(item,name,scale,offset,dn_offset)
        corrections[name]=[float(scale),float(offset)]
        arrays.append(arr*scale+offset)
    arr=np.stack(arrays)
    valid=np.isfinite(arr).all(0)&(clear|cloudy)
    return np.nan_to_num(arr,nan=0).clip(0,1),clear&valid,cloudy&valid,corrections


def radar(item,crs,affine,size):
    arr=np.stack([read_asset(item.assets[b],crs,affine,size)[0] for b in ('vv','vh')])
    valid=np.isfinite(arr).all(0)&(arr>0).all(0)
    db=10*np.log10(np.maximum(np.nan_to_num(arr,nan=1e-6),1e-6))
    return ((db.clip(-25,0)+25)/25),valid


def collect_area(catalog, area, args):
    name,lon,lat,split=area
    out=Path(args.out)/name; out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    settings=[args.dates,args.size,args.max_dates,args.max_sar_gap,args.dn_offset]
    if args.balanced_clouds: settings.append('balanced_clouds')
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['settings'] == settings:
            print(f'{name}: already complete',flush=True); return
        raise ValueError(f'{name}: settings changed; use a new --out directory')
    crs,affine,bbox=grid(lon,lat,args.size)
    from planetary_computer import sign
    def search(collection):
        return list(catalog.search(collections=[collection],bbox=bbox,datetime=args.dates,max_items=500).items())
    s2=[i for i in search('sentinel-2-l2a') if all(b in i.assets for b in (*BANDS,'SCL'))]
    s1=[i for i in search('sentinel-1-rtc') if all(b in i.assets for b in ('vv','vh'))]
    if not s1 or not s2: raise RuntimeError('No overlapping Sentinel-1/2 search results')
    # Select across the window, prefer optical dates with near-time radar; no duplicate optical dates.
    s2.sort(key=dt); selected=[]; seen=set()
    for item in s2:
        day=dt(item).date()
        if day in seen: continue
        nearest=min(s1,key=lambda i:abs((dt(i)-dt(item)).total_seconds()))
        gap=abs((dt(nearest)-dt(item)).total_seconds())/86400
        if gap<=args.max_sar_gap:
            selected.append((item,nearest,gap)); seen.add(day)
    if len(selected)>args.max_dates:
        if args.balanced_clouds:
            def pick(items, k):
                if k<=0 or not items: return []
                if len(items)<=k: return items
                return [items[i] for i in np.linspace(0,len(items)-1,k,dtype=int)]
            def cc(triple):
                return float(triple[0].properties.get('eo:cloud_cover', 50.0))
            clear_b=[x for x in selected if cc(x)<20.0]
            mixed_b=[x for x in selected if 20.0<=cc(x)<=70.0]
            cloud_b=[x for x in selected if cc(x)>70.0]
            # Target ~50% clear targets/context, ~30% partial clouds, ~20% heavy clouds
            q_clear=max(1, round(args.max_dates*0.50))
            q_mixed=max(1, round(args.max_dates*0.30))
            q_cloud=max(1, args.max_dates-q_clear-q_mixed)
            chosen=pick(clear_b, q_clear)+pick(mixed_b, q_mixed)+pick(cloud_b, q_cloud)
            chosen_ids={id(x) for x in chosen}
            if len(chosen)<args.max_dates:
                rest=[x for x in selected if id(x) not in chosen_ids]
                chosen+=pick(rest, args.max_dates-len(chosen))
            selected=sorted(chosen, key=lambda x: dt(x[0]))
        else:
            selected=[selected[i] for i in np.linspace(0,len(selected)-1,args.max_dates,dtype=int)]
    rows=[]; radar_cache={}
    for item,nearest,gap in selected:
        try:
            opt,clear,cloud,corrections=optical(sign(item),crs,affine,args.size,args.dn_offset)
            if (clear|cloud).mean()<.95: continue
            if nearest.id not in radar_cache:
                radar_cache[nearest.id]=radar(sign(nearest),crs,affine,args.size)
            sar,valid=radar_cache[nearest.id]
            if valid.mean()<.95: continue
            fn=f'{len(rows):03d}.npz'
            np.savez_compressed(out/fn,optical=opt.astype(np.float16),sar=sar.astype(np.float16),
                                clear=clear,cloud=cloud,sar_valid=valid)
            rows.append(dict(file=fn,optical_id=item.id,sar_id=nearest.id,date=dt(item).isoformat(),
                             processing_baseline=item.properties.get('s2:processing_baseline'),
                             sar_date=dt(nearest).isoformat(),gap_days=gap,clear=float(clear.mean()),
                             cloud=float(cloud.mean()),radiometry=corrections))
            print(f'{name} {rows[-1]["date"]}: clear={clear.mean():.1%}, cloud={cloud.mean():.1%}',flush=True)
        except Exception as exc:
            print(f'{name}: skipped {item.id}: {exc}',flush=True)
    if len(rows)<4: raise RuntimeError(f'{name}: only {len(rows)} usable dates; try longer range')
    payload=dict(area=name,split=split,center=[lon,lat],crs=crs.to_string(),transform=list(affine)[:6],
                 bands=list(BANDS),settings=settings,dates=rows)
    tmp=out/'manifest.tmp'; tmp.write_text(json.dumps(payload,indent=2)); tmp.replace(manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='data/temporal_pilot'); p.add_argument('--dates',default='2025-06-01/2025-09-30')
    p.add_argument('--size',type=int,default=768,help='Grid width/height at 10 m'); p.add_argument('--max-dates',type=int,default=16)
    p.add_argument('--max-sar-gap',type=float,default=12); p.add_argument('--area',action='append',choices=[a[0] for a in AREAS])
    p.add_argument('--balanced-clouds',action='store_true',help='Balance clear (<20%), partial (20-70%), and cloudy (>70%) dates using eo:cloud_cover')
    p.add_argument('--dn-offset',type=int,choices=[-1000,0],help='Only when verified by provider: fallback DN offset if assets lack scale/offset, at 1/10000 quantification')
    args=p.parse_args()
    if args.size<256 or args.max_dates<4 or args.max_sar_gap<=0: p.error('Invalid size/date/gap settings')
    from pystac_client import Client
    from pystac_client.stac_api_io import StacApiIO
    catalog=Client.open(STAC,stac_io=StacApiIO(timeout=30,max_retries=2))
    failures=[]
    with rasterio.Env(GDAL_HTTP_TIMEOUT='45',GDAL_HTTP_MAX_RETRY='2',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        for area in AREAS:
            if args.area and area[0] not in args.area: continue
            try: collect_area(catalog,area,args)
            except Exception as exc: print(f'FAILED {area[0]}: {exc}',flush=True); failures.append(area[0])
    if failures: raise SystemExit('Incomplete areas: '+', '.join(failures))


if __name__=='__main__': main()
