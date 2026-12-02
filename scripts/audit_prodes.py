from pathlib import Path
import pyogrio
import pandas as pd

# Caminho a partir da pasta do projeto: funciona rodando de qualquer pasta
RAIZ = Path(__file__).resolve().parents[1]
path = RAIZ / "data/raw/inpe/prodes/yearly_deforestation_amazonia_legal_v20261119.shp"

columns = [
    "year",
    "main_class",
    "class_name",
    "sub_class",
    "area_km",
    "uuid",
    "def_cloud",
    "pub_date"
]

df = pyogrio.read_dataframe(
    path,
    columns=columns,
    read_geometry=False
)

print("\n=== DIMENSÕES DA BASE ===")
print(df.shape)

print("\n=== REGISTROS POR ANO ===")
print(df["year"].value_counts().sort_index())

print("\n=== CLASSES PRINCIPAIS ===")
print(df["main_class"].value_counts(dropna=False))

print("\n=== CLASSES ===")
print(df["class_name"].value_counts(dropna=False))

print("\n=== SUBCLASSES ===")
print(df["sub_class"].value_counts(dropna=False))

print("\n=== CLASSES PRINCIPAIS POR ANO ===")
print(pd.crosstab(df["year"], df["main_class"]))

print("\n=== VALORES AUSENTES ===")
print(df.isna().sum())

print("\n=== UUIDS DUPLICADOS ===")
print(df["uuid"].dropna().duplicated().sum())

print("\n=== ÁREAS NÃO POSITIVAS ===")
print((df["area_km"] <= 0).sum())

print("\n=== ESTATÍSTICAS DAS ÁREAS (km²) ===")
print(df["area_km"].describe())

print("\n=== ÁREA INFORMADA POR ANO (km²) ===")
print(df.groupby("year")["area_km"].sum())

print("\n=== DISTRIBUIÇÃO DE DEF_CLOUD ===")
print(df["def_cloud"].describe())

print("\n=== DATAS DE PUBLICAÇÃO ===")
print(df["pub_date"].value_counts(dropna=False))