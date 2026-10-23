"""Marine 15 Oct item 5: put every reference and estimated location on glaciers and drainages, to
judge whether a location difference stays on the same flow path or lands in another valley.

Layers (USGS National Map ArcGIS REST, cached under data/reference/geo/<cluster>_*.geojson):
  HUC-12 subwatersheds  wbd/MapServer/6     (huc12, name, tohuc = the HUC-12 it drains into)
  glaciers              nhd/MapServer/12    Waterbody large scale, FTYPE 378 (Ice Mass), GNIS name
  HUC-10 watersheds     wbd/MapServer/5     (huc10, name: the river basin)
Points per event: ESEC point, ESEC top and toe, and every method location in
data/esec_loc/diag/locations_all.csv (v4 / analyst picks, envelope onset / peak / centroid,
env-loc, AmpLoc first / strongest window).
Per point: HUC-12 and HUC-10, glacier containing it (or nearest within 1 km). Per method point vs the ESEC point: same HUC-12, or downstream / upstream of it
along the tohuc chain, or a different drainage; and whether both drain to the same HUC-10.

`combined` places the 17 Oct item 1 combinations (esec_combine.py: median, sum and product of the
onset, centroid and everything sets) the same way, against the same ESEC points.

Run in the `surface` env (shapely, pyproj):
    ~/miniconda3/envs/surface/bin/python scripts/esec_drainage.py [combined]
Out: data/esec_loc/drainage/{points,relations}.csv, combined_{points,relations}.csv
"""
import json
import os
import sys
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform
from shapely.strtree import STRtree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'data', 'esec_loc')
GEO = os.path.join(REPO, 'data', 'reference', 'geo')
DST = os.path.join(OUT, 'drainage')
SVC = 'https://hydro.nationalmap.gov/arcgis/rest/services'
LAYERS = {'huc12': ('wbd/MapServer/6', '1=1', 'huc12,name,tohuc'),
          'glacier': ('nhd/MapServer/12', 'FTYPE=378', 'GNIS_NAME,AREASQKM'),
          'huc10': ('wbd/MapServer/5', '1=1', 'huc10,name')}
# NHD named flowlines (nhd/MapServer/6) were dropped: the service times out (504) on them even in
# ~5 km tiles. River names come from the WBD HUC-12 / HUC-10 names and the HUC-12 tohuc chain.
SUMMITS = {'rainier': (46.8529, -121.7604), 'sthelens': (46.1914, -122.1956), 'hood': (45.3735, -121.6959),
           'baker': (48.7768, -121.8144), 'adams': (46.2024, -121.4909), 'glacierpeak': (48.1125, -121.1139)}
HALF = 0.35         # deg: layers fetched within summit +- HALF (points further out get no HUC)
TILE = {'huc12': 1.0, 'glacier': 0.24, 'huc10': 1.0}     # per-request tile size, deg
EXTENT = {'huc12': HALF, 'glacier': 0.12, 'huc10': HALF}   # glaciers only near the summit
UTM = Transformer.from_crs(4326, 32610, always_xy=True).transform     # UTM 10N, metres
COMBINED = ['onset', 'centroid', 'everything']      # esec_combine.py sets, kind = <set>_<how>


def fetch(layer, bbox, page=500, simplify=0.0001):
    """All features of a layer in bbox (lon0, lat0, lon1, lat1) as GeoJSON features (paged;
    geometry generalised to ~10 m, which is plenty for which-valley questions)."""
    import time
    path, where, fields = LAYERS[layer]
    feats, off = [], 0
    while True:
        q = urllib.parse.urlencode(dict(geometry=','.join(f'{v:.5f}' for v in bbox), geometryType='esriGeometryEnvelope',
                                        inSR=4326, outSR=4326, spatialRel='esriSpatialRelIntersects', where=where,
                                        outFields=fields, returnGeometry='true', maxAllowableOffset=simplify, f='geojson',
                                        resultOffset=off, resultRecordCount=page))
        for attempt in range(2):
            try:
                with urllib.request.urlopen(f'{SVC}/{path}/query?{q}', timeout=300) as r:
                    d = json.load(r)
                break
            except OSError:
                if attempt == 1:
                    raise
                time.sleep(10)
        if 'error' in d:
            raise RuntimeError(f'{layer}: {d["error"]}')
        f = d.get('features', [])
        feats += f
        if len(f) < page:
            return feats
        off += len(f)


def fetch_split(name, t, depth=0):
    """fetch(), splitting the tile into four when the server times out (up to 3 levels)."""
    try:
        return fetch(name, t)
    except OSError as ex:
        if depth >= 3:
            raise
        print('   split', name, [round(v, 3) for v in t], repr(ex)[:60], flush=True)
        a, b, c, d = t
        mx, my = (a + c) / 2, (b + d) / 2
        return [f for q in [(a, b, mx, my), (mx, b, c, my), (a, my, mx, d), (mx, my, c, d)] for f in fetch_split(name, q, depth + 1)]


def tiles(bbox, step):
    lon0, lat0, lon1, lat1 = bbox
    for a in np.arange(lon0, lon1, step):
        for b in np.arange(lat0, lat1, step):
            yield (a, b, min(a + step, lon1), min(b + step, lat1))


def layer(cluster, name, bbox):
    """Layer features in bbox, fetched tile by tile (the service times out on large boxes)
    and de-duplicated; cached per cluster."""
    p = os.path.join(GEO, f'{cluster}_{name}.geojson')
    if not os.path.exists(p):
        seen, feats = set(), []
        for t in tiles(bbox, TILE[name]):
            for f in fetch_split(name, t):
                key = json.dumps(f['properties'], sort_keys=True) + json.dumps(f['geometry'])[:200]
                if key not in seen:
                    seen.add(key)
                    feats.append(f)
            print('  ', cluster, name, 'tile', [round(v, 2) for v in t], len(feats), flush=True)
        json.dump(dict(type='FeatureCollection', features=feats), open(p, 'w'))
    feats = [f for f in json.load(open(p))['features'] if f.get('geometry')]
    geoms = [transform(UTM, shape(f['geometry'])) for f in feats]
    geoms = [g.buffer(0) if 'Polygon' in g.geom_type else g for g in geoms]       # repair rings, keep lines
    return feats, geoms, STRtree(geoms)


def points():
    """Every point to classify: eventid, kind (esec, top, toe or a method), lat, lon."""
    ev = pd.read_csv(os.path.join(OUT, 'events.csv'))
    la = pd.read_csv(os.path.join(OUT, 'diag', 'locations_all.csv'))
    ev = ev[ev.eventid.isin(la.eventid)]
    rows = []
    for r in ev.itertuples():
        rows.append(dict(eventid=r.eventid, kind='esec', lat=r.latitude, lon=r.longitude))
        for k in ('top', 'toe'):
            if pd.notna(getattr(r, f'{k}Lat')):
                rows.append(dict(eventid=r.eventid, kind=k, lat=getattr(r, f'{k}Lat'), lon=getattr(r, f'{k}Lon')))
    rows += [dict(eventid=r.eventid, kind=r.method, lat=r.lat, lon=r.lon) for r in la.itertuples()]
    p = pd.DataFrame(rows)
    # cluster = nearest volcano summit to the ESEC point
    e = p[p.kind == 'esec']
    near = {r.eventid: min(SUMMITS, key=lambda v: np.hypot(r.lat - SUMMITS[v][0], (r.lon - SUMMITS[v][1]) * np.cos(np.radians(r.lat))))
            for r in e.itertuples()}
    p['cluster'] = p.eventid.map(near)
    return p


def classify(p):
    out = []
    for cl, g in p.groupby('cluster'):
        la, lo = SUMMITS[cl]
        L = {n: layer(cl, n, (lo - EXTENT[n] / np.cos(np.radians(la)), la - EXTENT[n], lo + EXTENT[n] / np.cos(np.radians(la)), la + EXTENT[n]))
             for n in LAYERS}
        print(cl, {n: len(v[0]) for n, v in L.items()}, flush=True)
        for r in g.itertuples():
            pt = transform(UTM, Point(r.lon, r.lat))
            row = r._asdict()
            hf, hg, ht = L['huc12']
            k = [i for i in ht.query(pt) if hg[i].covers(pt)]
            if k:
                a = hf[k[0]]['properties']
                row.update(huc12=a['huc12'], huc_name=a['name'], tohuc=a['tohuc'])
            gf, gg, gt = L['glacier']
            if gg:
                i = int(gt.nearest(pt))
                dist = gg[i].distance(pt)
                if dist <= 1000:
                    row.update(glacier=gf[i]['properties'].get('GNIS_NAME') or 'unnamed ice', glacier_m=round(dist))
            tf, tg, tt = L['huc10']
            k = [i for i in tt.query(pt) if tg[i].covers(pt)]
            if k:
                row.update(huc10_name=tf[k[0]]['properties']['name'])
            out.append(row)
    return pd.DataFrame(out).drop(columns=['Index'])


def downstream(h, tohuc, limit=30):
    """HUC-12 chain from h following tohuc."""
    chain = [h]
    while len(chain) < limit and tohuc.get(chain[-1]) and tohuc[chain[-1]] not in chain:
        chain.append(tohuc[chain[-1]])
    return chain


def relate(P):
    # tohuc from every downloaded HUC-12, not only the ones holding a point
    tohuc = {}
    for f in os.listdir(GEO):
        if f.endswith('_huc12.geojson'):
            for x in json.load(open(os.path.join(GEO, f)))['features']:
                tohuc[x['properties']['huc12']] = x['properties']['tohuc']
    ev = pd.read_csv(os.path.join(OUT, 'events.csv')).set_index('eventid')
    rows = []
    for eid, g in P.groupby('eventid'):
        ref = g[g.kind == 'esec'].iloc[0]
        if pd.isna(ref.get('huc12')):
            continue
        down = downstream(ref.huc12, tohuc)
        for r in g[g.kind != 'esec'].itertuples():
            if pd.isna(r.huc12):
                rel = 'no HUC'
            elif r.huc12 == ref.huc12:
                rel = 'same'
            elif r.huc12 in down:
                rel = 'downstream'
            elif ref.huc12 in downstream(r.huc12, tohuc):
                rel = 'upstream'
            else:
                rel = 'other drainage'
            x = (r.lon - ref.lon) * 111.32 * np.cos(np.radians(ref.lat))
            y = (r.lat - ref.lat) * 110.57
            rows.append(dict(eventid=eid, name=ev.loc[eid, 'name'], type=ev.loc[eid, 'type'], kind=r.kind, dist_km=round(float(np.hypot(x, y)), 2),
                             relation=rel, same_huc10=bool(pd.notna(r.huc12) and str(r.huc12)[:10] == str(ref.huc12)[:10]),
                             esec_huc=ref.huc_name, huc=r.huc_name, esec_glacier=ref.get('glacier'), glacier=r.glacier,
                             same_glacier=bool(pd.notna(r.glacier) and r.glacier == ref.get('glacier')),
                             esec_huc10=ref.get('huc10_name'), huc10=r.huc10_name))
    return pd.DataFrame(rows)


def combined():
    c = pd.read_csv(os.path.join(OUT, 'combine', 'locations.csv'))
    c = c[c.set.isin(COMBINED) & c.how.isin(['median', 'sum', 'product'])]
    e = points()
    e = e[e.kind == 'esec']
    p = pd.concat([e, pd.DataFrame(dict(eventid=c.eventid.values, kind=(c.set + '_' + c.how).values, lat=c.lat.values, lon=c.lon.values))],
                  ignore_index=True)
    p['cluster'] = p.eventid.map(e.set_index('eventid').cluster)
    P = classify(p)
    R = relate(P)
    P[P.kind != 'esec'].to_csv(os.path.join(DST, 'combined_points.csv'), index=False)
    R.to_csv(os.path.join(DST, 'combined_relations.csv'), index=False)
    print(pd.crosstab(R.kind, R.relation).to_string())


def main():
    os.makedirs(GEO, exist_ok=True)
    os.makedirs(DST, exist_ok=True)
    P = classify(points())
    P.to_csv(os.path.join(DST, 'points.csv'), index=False)
    R = relate(P)
    R.to_csv(os.path.join(DST, 'relations.csv'), index=False)
    pd.set_option('display.width', 220)
    M = ['a4', 'a3', 'analyst', 'enveloc', 'amp_max', 'env_onset', 'env_peak', 'top', 'toe']
    print('\nrelation of each location to the ESEC point (counts):')
    print(pd.crosstab(R.kind, R.relation).reindex(M).fillna(0).astype(int).to_string())
    print('\nmedian distance (km) by relation:')
    print(R[R.kind.isin(M)].groupby('relation').dist_km.agg(['size', 'median']).round(2).to_string())
    print('\nlocations > 5 km from ESEC, by relation:')
    far = R[R.kind.isin(M) & (R.dist_km > 5)]
    print(pd.crosstab(far.kind, far.relation).to_string())


if __name__ == '__main__':
    combined() if sys.argv[1:] == ['combined'] else main()
