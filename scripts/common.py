from pathlib import Path
import yaml
import geopandas as gpd
import shapely
ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT/'configs/config.yaml').read_text())
RAW = ROOT/'data/raw'
INTERIM = ROOT/'data/interim'
OUT = ROOT/'data/processed'
CRS = CFG['spatial']['crs']
YEARS = range(CFG['temporal']['start'], CFG['temporal']['end']+1)
for p in (RAW/'ibge', RAW/'inpe', INTERIM, OUT): p.mkdir(parents=True, exist_ok=True)
def read(path, **kwargs):
    g = gpd.read_file(path, engine='pyogrio', **kwargs)
    if g.crs is None: raise ValueError(f'CRS ausente: {path}')
    return g.to_crs(CRS)
def configured_file(key):
    value = CFG['sources'][key]
    if not value: raise ValueError(f'Configure sources.{key} após inspeção dos dados.')
    return ROOT/value

def polygonal(g):
    # repair invalid inputs and retain polygon components only
    g = g.copy()
    g.geometry = g.geometry.make_valid()
    g = g.explode(index_parts=False, ignore_index=True)
    return g[g.geom_type.isin(['Polygon','MultiPolygon']) & ~g.is_empty].copy()
