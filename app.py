"""Dashboard PRODES / IBGE. Execute: streamlit run app.py.
Não altera dados processados nem o notebook. Indicadores calculados a partir
do painel atualizado; perfis KMeans importados do notebook.
"""
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

PASTA = Path(__file__).resolve().parent / "data" / "processed"
ALFA = .05
INI, FIM = 2008, 2025
PIB_INI, PIB_FIM = 2008, 2021
VERDE = "#207F69"
CORES = ["#207F69", "#B77836", "#527FA0", "#8066A6", "#B64E55", "#83A74F", "#C49C45", "#477E85", "#8B7462"]
FAIXAS = ["Baixo", "Médio", "Alto"]
ROTULOS = {"area_km2": "Área desmatada (km²)", "pct_area_mun": "% da área municipal", "NM_MUN": "Município", "SIGLA_UF": "UF", "ano": "Ano", "var_rebanho_por_km2": "Variação do rebanho (cabeças/km² de área total)", "pib_per_capita_ref": "PIB per capita médio 2008–2021 (R$)", "densidade_rebanho_fim": "Densidade bovina (cabeças/km² de área total)"}
FEATURES = ["pct_desmatado_periodo", "densidade_rebanho_fim", "var_rebanho_por_km2", "pib_per_capita_ref"]

st.set_page_config(page_title="Amazônia Legal | Desmatamento", page_icon="🌳", layout="wide")


def fmt(v, casas=2):
    if pd.isna(v) or not np.isfinite(v):
        return "—"
    return f"{v:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def p_fmt(p):
    return "—" if not np.isfinite(p) else ("< 0,001" if p < .001 else fmt(p, 4))


def assinatura(nome):
    f = PASTA / nome
    return (f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None


@st.cache_data(show_spinner=False)
def carregar_dados(assinaturas):
    painel = pd.read_parquet(PASTA / "painel_municipio_ano.parquet")
    geo = json.loads((PASTA / "municipios.geojson").read_text(encoding="utf-8"))
    painel["CD_MUN"] = painel["CD_MUN"].astype(str)
    for f in geo["features"]:
        f["properties"]["CD_MUN"] = str(f["properties"]["CD_MUN"])
    if "area_tot_km2" not in painel:
        raise ValueError("Painel antigo: falta area_tot_km2. Execute o preparar_dados.py atualizado.")
    if not set(range(INI, FIM + 1)).issubset(set(painel.ano)):
        raise ValueError("Painel incompleto: são necessários os anos de 2008 a 2025.")
    if not (np.isfinite(painel.area_tot_km2) & (painel.area_tot_km2 > 0)).all():
        raise ValueError("Área total municipal inválida no painel.")
    municipal = indicadores_referencia(painel)
    return painel, municipal, geo


def agregar(painel_selecao, inicio, fim):
    """Uma linha por município; sem imputação dos extremos do rebanho."""
    base = painel_selecao.groupby(["CD_MUN", "NM_MUN", "SIGLA_UF", "area_mun_km2", "area_tot_km2"], as_index=False)["area_km2"].sum()
    base["pct_area_mun"] = 100 * base["area_km2"] / base["area_mun_km2"]
    for ano, col in [(inicio, "rebanho_inicio"), (fim, "rebanho_fim")]:
        serie = painel_selecao.loc[painel_selecao["ano"].eq(ano)].set_index("CD_MUN")["rebanho_bovino"]
        base[col] = base["CD_MUN"].map(serie)
    base["var_rebanho_por_km2"] = (base["rebanho_fim"] - base["rebanho_inicio"]) / base["area_tot_km2"]
    base["densidade_rebanho_fim"] = base["rebanho_fim"] / base["area_tot_km2"]
    return base.replace([np.inf, -np.inf], np.nan)


def indicadores_referencia(painel):
    base = agregar(painel[painel.ano.between(INI, FIM)], INI, FIM)
    base = base.rename(columns={"area_km2": "desm_km2_periodo", "pct_area_mun": "pct_desmatado_periodo"})
    econ = painel[painel.ano.between(PIB_INI, PIB_FIM) & painel.ano.ne(2010)].copy()
    econ["pib_per_capita_ref"] = econ.pib_mil_reais * 1000 / econ.populacao.where(econ.populacao > 0)
    econ = econ.replace([np.inf, -np.inf], np.nan)
    medias = econ.groupby("CD_MUN", as_index=False).agg(pib_per_capita_ref=("pib_per_capita_ref", "mean"), populacao_ref=("populacao", "mean"))
    return base.merge(medias, on="CD_MUN", how="left", validate="one_to_one")


def faixas_pib(municipal):
    ref = municipal[["CD_MUN", "pib_per_capita_ref"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    try:
        ref["Faixa de PIB"] = pd.qcut(ref.pib_per_capita_ref, 3, labels=FAIXAS)
    except ValueError:
        ref["Faixa de PIB"] = np.nan
    return ref.dropna(subset=["Faixa de PIB"])


def teste_economia(dados, coluna):
    grupos = [dados.loc[dados["Faixa de PIB"].eq(f), coluna].dropna() for f in FAIXAS]
    if all(len(g) >= 5 for g in grupos) and dados[coluna].nunique() > 1:
        return (*stats.kruskal(*grupos), grupos)
    return np.nan, np.nan, grupos


def p_texto(p):
    return "p " + ("= " if np.isfinite(p) and p >= .001 else "") + p_fmt(p)


def grafico(fig, altura=390):
    fig.update_layout(height=altura, margin=dict(l=10, r=10, t=20, b=10), legend_title_text="", hoverlabel=dict(namelength=-1), font=dict(size=13))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def mapa(df, coluna, geo, categorico=False):
    # Contornos apenas dos municípios selecionados; enquadramento pelo bounding box.
    codigos = set(df["CD_MUN"])
    features = [f for f in geo["features"] if f["properties"]["CD_MUN"] in codigos]
    geo_sel = {"type": "FeatureCollection", "features": features}
    if not features:
        st.info("Não há geometria para a seleção.")
        return
    # Choropleth geográfico com zoom automático, sem token de mapas.
    opcoes = dict(color_discrete_map={f"Perfil {i}": cor for i, cor in enumerate(CORES)}) if categorico else dict(color_continuous_scale="YlOrRd")
    fig = px.choropleth(df, geojson=geo_sel, locations="CD_MUN", featureidkey="properties.CD_MUN", color=coluna, hover_name="NM_MUN", hover_data={"CD_MUN": False, "SIGLA_UF": True}, labels=ROTULOS, **opcoes)
    fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator")
    fig.update_traces(marker_line_width=.4, marker_line_color="#777777")
    grafico(fig, 510)


def tabela(df):
    st.dataframe(df, hide_index=True, width="stretch")


def spearman(df):
    if len(df) < 3 or any(df[c].nunique() < 2 for c in ["var_rebanho_por_km2", "pct_area_mun"]):
        return np.nan, np.nan
    return stats.spearmanr(df["var_rebanho_por_km2"], df["pct_area_mun"])


def log_sinal(s):
    return np.sign(s) * np.log1p(np.abs(s))


def resumo(s):
    s = s.dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    return {"n": len(s), "Média": s.mean(), "Mediana": s.median(), "Desvio padrão": s.std(), "Variância": s.var(), "Assimetria": s.skew(), "Curtose (excesso)": s.kurt(), "Outliers (IQR)": int(((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum())}


@st.cache_data(show_spinner=False)
def carregar_perfis(k, assinatura_arquivo):
    """Lê os rótulos exportados pelo notebook, sem retreinar o KMeans."""
    arquivo = f"clusters_municipios_k{k}.parquet"
    if assinatura_arquivo is None:
        raise FileNotFoundError(f"Arquivo ausente: {arquivo}")
    perfis = pd.read_parquet(PASTA / arquivo, columns=["CD_MUN", "perfil"])
    if perfis[["CD_MUN", "perfil"]].isna().any().any():
        raise ValueError(f"{arquivo}: códigos ou perfis ausentes.")
    perfis["CD_MUN"] = perfis["CD_MUN"].astype(str)
    if perfis.CD_MUN.duplicated().any():
        raise ValueError(f"{arquivo}: códigos municipais duplicados.")
    if set(perfis.perfil.unique()) != set(range(k)):
        raise ValueError(f"{arquivo}: esperados rótulos de 0 a {k-1}.")
    return perfis


def perfis_referencia(municipal, k):
    perfis = carregar_perfis(k, assinatura(f"clusters_municipios_k{k}.parquet"))
    if not set(perfis.CD_MUN).issubset(set(municipal.CD_MUN)):
        raise ValueError("Há códigos de municípios fora do painel atualizado.")
    return municipal.merge(perfis, on="CD_MUN", how="left", validate="one_to_one")


nomes = ["painel_municipio_ano.parquet", "municipios.geojson"]
assinaturas = tuple(assinatura(n) for n in nomes)
if any(a is None for a in assinaturas):
    st.title("Desmatamento na Amazônia Legal")
    st.error("Arquivos processados ausentes: " + ", ".join(n for n, a in zip(nomes, assinaturas) if a is None))
    st.code("python scripts/preparar_dados.py\nstreamlit run app.py", language="bash")
    st.stop()
try:
    painel, municipal, geo = carregar_dados(assinaturas)
except Exception as exc:
    st.error(f"Não foi possível carregar os dados processados: {exc}")
    st.stop()

PAGINAS = ["01 · Visão geral", "02 · Exploração dos dados", "03 · Pecuária", "04 · Economia", "05 · Perfis", "06 · Metodologia"]
st.sidebar.title("🌳 Amazônia Legal")
st.sidebar.caption("INPE / PRODES + IBGE · UFSJ")
pagina = st.sidebar.radio("Navegação", PAGINAS)
st.sidebar.divider()
st.sidebar.header("Recorte territorial")
ufs = st.sidebar.multiselect("Estados (UF)", sorted(painel["SIGLA_UF"].unique()), default=sorted(painel["SIGLA_UF"].unique()))
catalogo = municipal[municipal["SIGLA_UF"].isin(ufs)].sort_values(["NM_MUN", "SIGLA_UF"])
labels = dict(zip(catalogo["CD_MUN"], catalogo["NM_MUN"] + " (" + catalogo["SIGLA_UF"] + ")"))
# Remover escolhas que ficaram fora das UFs selecionadas.
if "municipios_filtro" in st.session_state:
    st.session_state["municipios_filtro"] = [c for c in st.session_state["municipios_filtro"] if c in labels]
municipios = st.sidebar.multiselect("Municípios (vazio = todos)", list(labels), format_func=labels.get, key="municipios_filtro")
codigos = municipios or list(labels)
if not codigos:
    st.warning("Selecione pelo menos uma UF.")
    st.stop()
territorio = painel[painel["CD_MUN"].isin(codigos)]
min_ano, max_ano = int(painel.ano.min()), int(painel.ano.max())
if pagina in PAGINAS[:4]:
    limite = min(FIM, max_ano) if pagina == PAGINAS[2] else max_ano
    padrao_fim = min(FIM, limite) if pagina in PAGINAS[2:4] else limite
    st.sidebar.header("Período de análise")
    if pagina == PAGINAS[2]:
        st.sidebar.caption("Rebanho: até 2025.")
    anos = st.sidebar.slider("Anos", min_ano, limite, (min_ano, padrao_fim), key="periodo_" + pagina[:2]) if limite > min_ano else (min_ano, limite)
else:
    anos = (INI, FIM)
    if pagina == PAGINAS[4]:
        st.sidebar.caption("Perfis fixos: 2008–2025.")

filtrado = territorio[territorio["ano"].between(*anos)]
base = agregar(filtrado, *anos)
if base.empty:
    st.warning("Não há registros neste recorte.")
    st.stop()
uf_colors = dict(zip(sorted(painel.SIGLA_UF.unique()), CORES))
st.caption("PRODES / INPE  •  IBGE / SIDRA  •  Ferramentas para Data Science — UFSJ")
st.title(pagina.split(" · ", 1)[1])
if pagina != PAGINAS[5]:
    st.caption(f"{len(codigos)} municípios selecionados · {anos[0]}–{anos[1]} · " + ", ".join(ufs))

# 01 — PANORAMA
if pagina == PAGINAS[0]:
    total = base.area_km2.sum()
    anual = filtrado.groupby("ano", as_index=False).area_km2.sum()
    pico = anual.loc[anual.area_km2.idxmax()]
    cols = st.columns(4)
    cols[0].metric("Área mapeada", fmt(total, 0) + " km²")
    cols[1].metric("% da área selecionada", fmt(100*total/base.area_mun_km2.sum()) + "%")
    cols[2].metric("Municípios com registro", f"{(base.area_km2>0).sum()} / {len(base)}")
    cols[3].metric("Ano de maior área", str(int(pico.ano)), fmt(pico.area_km2, 0)+" km²", delta_color="off")
    st.subheader("Evolução anual")
    grafico(px.line(anual, x="ano", y="area_km2", markers=True, labels=ROTULOS, color_discrete_sequence=[VERDE]))
    st.caption("Incrementos anuais do PRODES.")
    st.subheader("Concentração territorial")
    medida = st.radio("Medida para mapa e ranking", ["area_km2", "pct_area_mun"], format_func=ROTULOS.get, horizontal=True)
    a,b = st.columns([3,2])
    with a:
        mapa(base, medida, geo)
    with b:
        ranking = base.nlargest(15, medida).sort_values(medida)
        ranking = ranking.assign(local=ranking.NM_MUN + " (" + ranking.SIGLA_UF + ")")
        grafico(px.bar(ranking, x=medida, y="local", orientation="h", labels={**ROTULOS,"local":"Município"}, color_discrete_sequence=[VERDE]), 510)
    uf = base.groupby("SIGLA_UF", as_index=False)[["area_km2", "area_mun_km2"]].sum()
    uf["pct_area_mun"] = 100*uf.area_km2/uf.area_mun_km2
    uf["participacao"] = 100*uf.area_km2/total if total > 0 else 0
    st.subheader("Comparação entre estados")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Área absoluta por UF**")
        grafico(px.bar(uf.sort_values("area_km2"), x="area_km2", y="SIGLA_UF", orientation="h", labels=ROTULOS, color_discrete_sequence=[VERDE]), 330)
    with c2:
        st.markdown("**Proporção da área selecionada por UF**")
        grafico(px.bar(uf.sort_values("pct_area_mun"), x="pct_area_mun", y="SIGLA_UF", orientation="h", labels=ROTULOS, color_discrete_sequence=["#B77836"]), 330)
    st.caption("Percentual da área municipal selecionada em cada UF.")
    with st.expander("Detalhamento por UF e download do recorte"):
        tabela(uf.sort_values("area_km2", ascending=False).round(2).rename(columns={**ROTULOS,"area_mun_km2":"Área selecionada (km²)","participacao":"Participação no total (%)"}))
        st.download_button("Baixar municípios selecionados (CSV)", base.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), "municipios_selecionados.csv", "text/csv")
    st.subheader("O que a pesquisa encontrou?")
    st.caption("Amazônia Legal inteira · 2008–2025 · PIB per capita médio 2008–2021.")
    ref_pec = municipal.rename(columns={"pct_desmatado_periodo": "pct_area_mun"}).dropna(subset=["var_rebanho_por_km2", "pct_area_mun"])
    rho_ref, p_ref = spearman(ref_pec)
    ref_eco = municipal.merge(faixas_pib(municipal)[["CD_MUN", "Faixa de PIB"]], on="CD_MUN", how="inner")
    h_ref, pe_ref, _ = teste_economia(ref_eco, "pct_desmatado_periodo")
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown(f"**Pecuária**\n\nρ = {fmt(rho_ref,3)} · {p_texto(p_ref)}")
        if np.isfinite(p_ref):
            st.caption("Associação significativa a 5%." if p_ref < ALFA else "Associação não significativa a 5%.")
    with c2:
        st.markdown(f"**Economia**\n\nH = {fmt(h_ref)} · {p_texto(pe_ref)}")
        if np.isfinite(pe_ref):
            st.caption("Diferença significativa a 5%." if pe_ref < ALFA else "Diferença não significativa a 5%.")
    with c3:
        st.markdown("**Perfis**")
        for k in (2, 4):
            try:
                ref_k = perfis_referencia(municipal, k)
                st.caption(f"k = {k} · {ref_k.perfil.notna().sum()} municípios classificados")
            except Exception as exc:
                st.caption(f"k = {k} · indisponível ({exc})")

# 02 — EDA
elif pagina == PAGINAS[1]:
    medida = st.radio("Variável municipal", ["pct_area_mun", "area_km2"], format_func=ROTULOS.get, horizontal=True)
    # Uma única amostra municipal para gráficos, estatísticas e normalidade.
    amostra = base.loc[np.isfinite(base[medida])].copy()
    s = amostra[medida]
    if s.empty:
        st.info("Não há valores municipais válidos na seleção.")
        st.stop()
    st.caption(f"Amostra: {len(amostra)} municípios · {ROTULOS[medida]} · {anos[0]}–{anos[1]}")
    r = resumo(s)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Mediana", fmt(r["Mediana"]))
    c2.metric("Média", fmt(r["Média"]))
    c3.metric("Assimetria", fmt(r["Assimetria"]))
    c4.metric("Outliers por IQR", fmt(r["Outliers (IQR)"],0))
    a,b = st.columns([3,2])
    with a:
        grafico(px.histogram(amostra, x=medida, nbins=35, labels=ROTULOS, color_discrete_sequence=[VERDE]))
    with b:
        grafico(px.box(amostra, y=medida, points="outliers", hover_name="NM_MUN", labels=ROTULOS, color_discrete_sequence=[VERDE]))
    if 3 <= len(s) <= 5000 and s.nunique() > 1:
        w,p = stats.shapiro(s)
        st.markdown(f"**Normalidade municipal — Shapiro–Wilk:** n = {len(s)} · W = {fmt(w,3)} · {p_texto(p)}. " + ("Rejeita-se a normalidade a 5%." if p < ALFA else "Não se rejeita a normalidade a 5%."))
    else:
        st.info("Shapiro–Wilk indisponível: são necessários pelo menos 3 valores válidos e não constantes.")
    st.caption("Mesma amostra nos gráficos e no teste; outliers e zeros válidos mantidos.")
    with st.expander("Estatísticas descritivas completas"):
        ref_eda = municipal[municipal.CD_MUN.isin(codigos)]
        linhas = {"Área (km²)": resumo(base.area_km2), "% da área": resumo(base.pct_area_mun), "Variação bovina/km² de área total": resumo(base.var_rebanho_por_km2), "PIB per capita médio (2008–2021)": resumo(ref_eda.pib_per_capita_ref)}
        if "populacao_ref" in ref_eda:
            linhas["População média (2008–2021)"] = resumo(ref_eda.populacao_ref)
        tabela(pd.DataFrame.from_dict(linhas, orient="index").rename_axis("Variável").reset_index().round(3))
        st.caption("PIB per capita e população: médias de 2008–2021 (sem 2010). Demais indicadores: período selecionado.")

# 03 — Pecuária
elif pagina == PAGINAS[2]:
    st.header("O crescimento do rebanho está associado ao desmatamento?")
    st.caption("Variação bovina por km² de área total × percentual desmatado dentro da Amazônia Legal.")
    if anos[0] == anos[1]:
        st.info("Escolha pelo menos dois anos para medir o crescimento do rebanho.")
        st.stop()
    dados = base.dropna(subset=["var_rebanho_por_km2", "pct_area_mun"]).copy()
    rho,p = spearman(dados)
    a,b,c = st.columns(3)
    a.metric("Municípios válidos", f"{len(dados)} / {len(base)}")
    b.metric("Spearman (ρ)", fmt(rho,3))
    c.metric("Valor-p", p_fmt(p))
    if np.isfinite(p):
        sentido = "positiva" if rho>0 else "negativa" if rho<0 else "nula"
        st.markdown(f"**Associação {sentido}** · " + ("significativa a 5%." if p<ALFA else "não significativa a 5%."))
    else:
        st.info("Amostra insuficiente ou variável constante para calcular Spearman.")
    if not dados.empty:
        dados["x_log"] = log_sinal(dados["var_rebanho_por_km2"])
        dados["y_log"] = np.log1p(dados["pct_area_mun"])
        fig = px.scatter(
            dados, x="x_log", y="y_log", color="SIGLA_UF",
            color_discrete_map=uf_colors, hover_name="NM_MUN",
            hover_data={"var_rebanho_por_km2": ":.2f", "pct_area_mun": ":.2f"},
            labels={**ROTULOS, "x_log": "Variação bovina · log(1 + |x|) com sinal",
                    "y_log": "% desmatado · log(1 + x)"}, opacity=.75,
        )
        fig.update_layout(updatemenus=[dict(
            type="buttons", direction="right", showactive=False,
            x=0, xanchor="left", y=1.02, yanchor="bottom",
            buttons=[
                dict(label="Marcar todas", method="restyle",
                     args=[{"visible": [True] * len(fig.data)}]),
                dict(label="Desmarcar todas", method="restyle",
                     args=[{"visible": ["legendonly"] * len(fig.data)}]),
            ],
        )])
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=65, b=10),
                          legend_title_text="", hoverlabel=dict(namelength=-1),
                          font=dict(size=13))
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        st.caption("Clique nas UFs da legenda para exibir ou ocultar pontos. "
                   "A visibilidade não altera o teste de Spearman, calculado com os valores originais.")
    st.caption(f"{len(base)-len(dados)} municípios excluídos por dados ausentes. Teste exploratório.")
    st.caption("Associação não implica causalidade.")

# 04 — Economia
elif pagina == PAGINAS[3]:
    st.header("A proporção desmatada difere entre faixas de PIB per capita?")
    ref = faixas_pib(municipal)
    if ref.empty:
        st.warning("Não foi possível definir três tercis distintos do PIB.")
        st.stop()
    dados = base.merge(ref, on="CD_MUN", how="inner", validate="one_to_one").dropna(subset=["pct_area_mun"])
    h,p,grupos = teste_economia(dados, "pct_area_mun")
    a,b,c = st.columns(3)
    a.metric("Municípios válidos", f"{len(dados)} / {len(base)}")
    b.metric("Kruskal–Wallis (H)", fmt(h,2))
    c.metric("Valor-p", p_fmt(p))
    if np.isfinite(p):
        st.markdown("**Resultado:** " + ("há evidência de diferença entre pelo menos duas distribuições (α = 5%)." if p<ALFA else "não há evidência suficiente de diferença entre as três distribuições a 5%."))
    else:
        st.info("Teste indisponível: são necessários pelo menos cinco municípios por faixa e variação no desmatamento.")
    if len(dados):
        escala = st.radio("Escala do gráfico", ["Normal", "Logarítmica"], horizontal=True, key="escala_economia")
        eixo_y = "pct_area_mun"
        if escala == "Logarítmica":
            # Preserva municípios com zero desmatamento.
            dados["pct_area_log"] = np.log1p(dados["pct_area_mun"])
            eixo_y = "pct_area_log"
        fig = px.box(
            dados, x="Faixa de PIB", y=eixo_y, color="Faixa de PIB",
            category_orders={"Faixa de PIB": FAIXAS}, color_discrete_sequence=CORES,
            points="outliers", hover_name="NM_MUN",
            hover_data={"pct_area_mun": ":.2f"} if escala == "Logarítmica" else None,
            labels={**ROTULOS, "pct_area_log": "% desmatado · ln(1 + x)"},
        )
        grafico(fig, 450)
        tab = dados.groupby("Faixa de PIB", observed=False).pct_area_mun.agg(["count","median","mean"]).reset_index().rename(columns={"count":"Municípios","median":"Mediana (%)","mean":"Média (%)"})
        tabela(tab.round(2))
    if np.isfinite(p) and p<ALFA:
        with st.expander("Comparações pós-teste (Mann–Whitney + Bonferroni)", expanded=True):
            linhas=[]
            for i,j in combinations(range(3),2):
                u,pp=stats.mannwhitneyu(grupos[i],grupos[j],alternative="two-sided")
                ajustado=min(1,3*pp)
                linhas.append({"Comparação":f"{FAIXAS[i]} × {FAIXAS[j]}","U":u,"p ajustado":p_fmt(ajustado),"Significativo a 5%":"Sim" if ajustado<ALFA else "Não"})
            tabela(pd.DataFrame(linhas))
    st.caption(f"{len(base)-len(dados)} municípios sem par válido. Teste exploratório.")

# 05 — Perfis
elif pagina == PAGINAS[4]:
    st.header("Quais perfis socioeconômicos e ambientais aparecem no território?")
    k = st.radio("Número de grupos (k)", [2, 4], horizontal=True, format_func=lambda v: f"k = {v}", key="k_perfis")
    try:
        municipal = perfis_referencia(municipal, k)
    except Exception as exc:
        st.error(f"Não foi possível carregar os perfis: {exc}")
        st.stop()
    sel = municipal[municipal.CD_MUN.isin(codigos)].copy()
    dados = sel.dropna(subset=["perfil"]).copy()
    st.caption("Período fixo: 2008–2025. Perfis exportados pelo notebook; filtros não alteram os agrupamentos.")
    if dados.empty:
        st.info("Nenhum município com perfil disponível no recorte.")
        st.stop()
    dados["Perfil"] = "Perfil " + dados.perfil.astype(int).astype(str)
    todos = [f"Perfil {i}" for i in range(k)]
    a,b,c = st.columns(3)
    a.metric("Municípios classificados", f"{len(dados)} / {len(sel)}")
    b.metric("Perfis presentes", str(dados.Perfil.nunique()))
    c.metric("Grupos do modelo", str(len(todos)))
    a,b=st.columns([3,2])
    with a:
        # Mapa usa a mesma paleta em todos os recortes.
        mapa(dados, "Perfil", geo, categorico=True)
    with b:
        cont = dados.Perfil.value_counts().reindex(todos,fill_value=0).rename_axis("Perfil").reset_index(name="Municípios")
        grafico(px.bar(cont,x="Perfil",y="Municípios",color="Perfil",category_orders={"Perfil":todos},color_discrete_map=dict(zip(todos,CORES))), 390)
    st.subheader("O que diferencia os perfis?")
    tabela(dados.groupby("Perfil")[FEATURES].median().rename(columns={"pct_desmatado_periodo":"% desmatado","densidade_rebanho_fim":"Bovinos/km² de área total (2025)","var_rebanho_por_km2":"Variação bovina/km² de área total","pib_per_capita_ref":"PIB per capita médio (R$)"}).reset_index().round(2))
    variavel=st.selectbox("Comparar a distribuição de",FEATURES,format_func=lambda c:{**ROTULOS,"pct_desmatado_periodo":"% da área desmatada"}.get(c,c))
    grafico(px.box(dados,x="Perfil",y=variavel,color="Perfil",category_orders={"Perfil":todos},color_discrete_map=dict(zip(todos,CORES)),hover_name="NM_MUN",labels={**ROTULOS,"pct_desmatado_periodo":"% da área desmatada"},points="outliers"))
    st.caption("Rótulos arbitrários e independentes entre k = 2 e k = 4; municípios sem perfil não aparecem no mapa.")

# 06 — MÉTODO
else:
    st.header("Dos dados públicos às perguntas de pesquisa")
    st.markdown("""**1. Coleta:** INPE/PRODES, incremento anual 2008–2025; IBGE, malha municipal da Amazônia Legal 2024; SIDRA, tabelas 3939 (rebanho), 5938 (PIB) e 6579 (população).

**2. Integração:** os polígonos são recortados nas divisas municipais (`geopandas.overlay`), em projeção equivalente, e suas áreas somadas por município e ano. Os indicadores econômicos e populacionais são ligados por código IBGE e ano.

**3. Análise:** distribuição, assimetria, curtose, IQR e testes de normalidade; Spearman para a pecuária; tercis de PIB e Kruskal–Wallis para a economia, com pós-teste quando aplicável; KMeans para os perfis.

**4. Visualização:** resultados de referência calculados sobre a base completa e análises recalculadas por recorte. KMeans: visualização dos agrupamentos exportados pelo notebook para k = 2 e k = 4, sem novo treinamento no dashboard.

### Limitações
- Zero significa nenhum desmatamento mapeado, não ausência comprovada; nuvens podem atrasar detecção.
- O percentual desmatado usa a área municipal dentro da Amazônia Legal, não a área florestal. A densidade e a variação bovinas usam a área total do município, pois o rebanho do IBGE abrange todo o município.
- Rebanho de referência até 2025; PIB per capita de referência é a média dos quocientes anuais PIB/população de 2008–2021, sem 2010. A população de referência é a média das estimativas disponíveis nesse intervalo. Valores monetários nominais, sem correção inflacionária.
- Os testes não controlam outros fatores nem dependência espacial. Filtrar repetidamente pode produzir resultados significativos por acaso.
- Perfis não são previsão nem classificação causal ou de risco.

### Fontes
[TerraBrasilis / INPE](https://terrabrasilis.dpi.inpe.br/downloads/) · [Malha da Amazônia Legal / IBGE](https://geoftp.ibge.gov.br/organizacao_do_territorio/estrutura_territorial/amazonia_legal/2024/) · [SIDRA / IBGE](https://sidra.ibge.gov.br/)
""")

