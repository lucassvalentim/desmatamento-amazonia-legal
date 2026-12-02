"""
Dashboard: desmatamento na Amazônia Legal (PRODES/INPE + IBGE).

Rodar localmente:  streamlit run app.py
Lê apenas os arquivos já preparados em data/processed (não precisa de geopandas).
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PASTA = Path(__file__).parent / "data" / "processed"

st.set_page_config(page_title="Desmatamento na Amazônia Legal", page_icon="🌳", layout="wide")


# ---------------------------------------------------------------- dados
@st.cache_data  # lê os arquivos uma vez só, e não a cada clique
def carregar_dados():
    painel = pd.read_parquet(PASTA / "painel_municipio_ano.parquet")
    municipal = pd.read_parquet(PASTA / "municipios_indicadores.parquet")
    geojson = json.loads((PASTA / "municipios.geojson").read_text(encoding="utf-8"))
    arquivo_clusters = PASTA / "clusters_municipios.parquet"
    if arquivo_clusters.exists():
        municipal = municipal.merge(pd.read_parquet(arquivo_clusters), on="CD_MUN", how="left")
    return painel, municipal, geojson


painel, municipal, geojson = carregar_dados()

# ---------------------------------------------------------------- filtros
st.sidebar.header("Filtros")
todas_ufs = sorted(painel["SIGLA_UF"].unique())
ufs = st.sidebar.multiselect("UF", todas_ufs, default=todas_ufs)
ano_min, ano_max = int(painel["ano"].min()), int(painel["ano"].max())
anos = st.sidebar.slider("Período", ano_min, ano_max, (ano_min, ano_max))
medida = st.sidebar.radio("Medida no mapa e no ranking", ["Área desmatada (km²)", "% da área do município"])

if not ufs:
    st.warning("Selecione ao menos uma UF.")
    st.stop()

filtrado = painel[painel["SIGLA_UF"].isin(ufs) & painel["ano"].between(*anos)]

# Um registro por município no período escolhido
por_municipio = filtrado.groupby(["CD_MUN", "NM_MUN", "SIGLA_UF", "area_mun_km2"], as_index=False).agg(
    area_km2=("area_km2", "sum"),
    rebanho_medio=("rebanho_bovino", "mean"),
)
por_municipio["pct_area_mun"] = 100 * por_municipio["area_km2"] / por_municipio["area_mun_km2"]
coluna = "area_km2" if medida.startswith("Área") else "pct_area_mun"

# ---------------------------------------------------------------- cabeçalho e KPIs
st.title("🌳 Desmatamento na Amazônia Legal")
st.caption(f"PRODES/INPE cruzado com dados municipais do IBGE · {', '.join(ufs) if len(ufs) < 9 else 'todas as UFs'} · {anos[0]}–{anos[1]}")

total = por_municipio["area_km2"].sum()
area_total = por_municipio["area_mun_km2"].sum()
maior = por_municipio.loc[por_municipio["area_km2"].idxmax()]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Desmatamento mapeado", f"{total:,.0f} km²".replace(",", "."))
k2.metric("% da área selecionada", f"{100 * total / area_total:.2f}%".replace(".", ","))
k3.metric("Municípios com desmatamento", f"{(por_municipio['area_km2'] > 0).sum()} de {len(por_municipio)}")
k4.metric("Município com mais desmatamento", f"{maior['NM_MUN']} ({maior['SIGLA_UF']})")

aba_mapa, aba_tempo, aba_rebanho, aba_perfis, aba_sobre = st.tabs(
    ["🗺️ Mapa e prioridades", "📈 Evolução", "🐄 Rebanho bovino", "🧩 Perfis (KMeans)", "ℹ️ Sobre"])

# ---------------------------------------------------------------- mapa + ranking
with aba_mapa:
    col_mapa, col_rank = st.columns([3, 2])
    with col_mapa:
        mapa = px.choropleth_map(
            por_municipio, geojson=geojson, locations="CD_MUN", featureidkey="properties.CD_MUN",
            color=coluna, hover_name="NM_MUN", hover_data={"SIGLA_UF": True, "area_km2": ":.1f",
                                                           "pct_area_mun": ":.2f", "CD_MUN": False},
            color_continuous_scale="YlOrRd", map_style="carto-positron",
            center={"lat": -6, "lon": -57}, zoom=3.4, opacity=0.8,
            labels={"area_km2": "km²", "pct_area_mun": "% da área"},
        )
        mapa.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=560)
        st.plotly_chart(mapa, width="stretch")
    with col_rank:
        st.subheader("Top 20 municípios prioritários")
        st.caption("Ordenados pela medida escolhida no filtro")
        top = por_municipio.nlargest(20, coluna)[["NM_MUN", "SIGLA_UF", "area_km2", "pct_area_mun"]]
        st.dataframe(
            top.rename(columns={"NM_MUN": "Município", "SIGLA_UF": "UF", "area_km2": "km²", "pct_area_mun": "% da área"}),
            hide_index=True, height=560,
            column_config={"km²": st.column_config.NumberColumn(format="%.1f"),
                           "% da área": st.column_config.NumberColumn(format="%.2f")},
        )

# ---------------------------------------------------------------- evolução
with aba_tempo:
    por_ano_uf = filtrado.groupby(["ano", "SIGLA_UF"], as_index=False)["area_km2"].sum()
    grafico = px.bar(por_ano_uf, x="ano", y="area_km2", color="SIGLA_UF",
                     labels={"area_km2": "km²", "ano": "Ano", "SIGLA_UF": "UF"},
                     title="Desmatamento mapeado por ano e UF")
    st.plotly_chart(grafico, width="stretch")

    por_uf = por_municipio.groupby("SIGLA_UF", as_index=False)[["area_km2", "area_mun_km2"]].sum()
    por_uf["pct"] = 100 * por_uf["area_km2"] / por_uf["area_mun_km2"]
    grafico = px.bar(por_uf.sort_values("pct"), x="pct", y="SIGLA_UF", orientation="h",
                     labels={"pct": "% da área da UF (dentro da Amazônia Legal)", "SIGLA_UF": "UF"},
                     title="Proporção da área desmatada no período, por UF")
    st.plotly_chart(grafico, width="stretch")

# ---------------------------------------------------------------- rebanho
with aba_rebanho:
    st.markdown("Cada ponto é um município. Os eixos estão em escala logarítmica, porque os valores variam muito.")
    dados = por_municipio[(por_municipio["area_km2"] > 0) & (por_municipio["rebanho_medio"] > 0)]
    grafico = px.scatter(dados, x="rebanho_medio", y="area_km2", color="SIGLA_UF", hover_name="NM_MUN",
                         log_x=True, log_y=True,
                         labels={"rebanho_medio": "Rebanho bovino médio no período (cabeças)",
                                 "area_km2": "Desmatamento no período (km²)", "SIGLA_UF": "UF"},
                         title="Rebanho bovino × desmatamento")
    st.plotly_chart(grafico, width="stretch")
    if len(dados) > 2:
        rho = dados["rebanho_medio"].corr(dados["area_km2"], method="spearman")
        st.metric("Correlação de Spearman (seleção atual)", f"{rho:.2f}".replace(".", ","))

# ---------------------------------------------------------------- perfis
with aba_perfis:
    if "perfil" not in municipal.columns:
        st.info("Rode o notebook (seção 7) para gerar os perfis de municípios.")
    else:
        sel = municipal[municipal["SIGLA_UF"].isin(ufs)].dropna(subset=["perfil"]).copy()
        sel["perfil"] = "Perfil " + sel["perfil"].astype(int).astype(str)
        mapa = px.choropleth_map(
            sel, geojson=geojson, locations="CD_MUN", featureidkey="properties.CD_MUN", color="perfil",
            hover_name="NM_MUN", map_style="carto-positron", center={"lat": -6, "lon": -57}, zoom=3.4,
            opacity=0.8, category_orders={"perfil": sorted(sel["perfil"].unique())},
        )
        mapa.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=520)
        st.plotly_chart(mapa, width="stretch")
        st.caption("Perfis calculados com KMeans sobre o período 2008–2024 (não mudam com o filtro de anos).")
        resumo = sel.groupby("perfil").agg(
            municipios=("CD_MUN", "count"),
            pct_desmatado=("pct_desmatado_periodo", "median"),
            rebanho_por_km2=("densidade_rebanho_fim", "median"),
            variacao_rebanho_km2=("var_rebanho_por_km2", "median"),
            pib_per_capita=("pib_per_capita_ref", "median"),
        ).round(2)
        st.dataframe(resumo, width="stretch")

# ---------------------------------------------------------------- sobre
with aba_sobre:
    st.markdown("""
**Fontes**
- INPE / PRODES: incremento anual de desmatamento na Amazônia Legal, 2008–2025 (835.364 polígonos)
- IBGE: malha dos municípios da Amazônia Legal (2024)
- IBGE / SIDRA: Pecuária Municipal (tab. 3939), PIB dos Municípios (tab. 5938), Estimativas de População (tab. 6579)

**Como as bases foram cruzadas:** os polígonos do PRODES foram recortados nas divisas municipais
(`geopandas.overlay`) e somados por município e ano. Os indicadores do IBGE foram ligados pelo código do município e o ano.

**Limitações**
- Zero significa *nenhum desmatamento mapeado pelo PRODES*, não ausência comprovada.
- O % usa a área do município dentro da Amazônia Legal, não a área de floresta.
- Associação não é causalidade.
""")
