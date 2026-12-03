"""Integra os dados do INPE/PRODES e do IBGE em data/processed."""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from tqdm.auto import tqdm

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"

ARQ_PRODES = RAW / "inpe" / "prodes" / "yearly_deforestation_amazonia_legal_v20261119.shp"
ARQ_MUNICIPIOS = RAW / "ibge" / "municipalities" / "Amazonia_Legal_Municipios_2024.shp"

# Projeção Albers equivalente, em metros, para preservar áreas.
CRS_AREA = "ESRI:102033"

ANOS = range(2008, 2026)

# Códigos das 9 UFs da Amazônia Legal: RO, AC, AM, RR, PA, AP, TO, MA, MT
UFS_AMAZONIA_LEGAL = "11,12,13,14,15,16,17,21,51"

# Indicadores do SIDRA: nome -> (tabela, variável, filtro extra)
INDICADORES_SIDRA = {
    "rebanho_bovino": ("3939", "105", "/c79/2670"),
    "pib_mil_reais": ("5938", "37", ""),
    "populacao": ("6579", "9324", ""),
}


def ler_municipios():
    """Lê a malha municipal e deixa só as colunas que usamos."""
    mun = gpd.read_file(ARQ_MUNICIPIOS).to_crs(CRS_AREA)
    # AREA_INT: área dentro da Amazônia Legal (usada com o desmatamento, que também é só de dentro).
    # AREA_TOT: área total do município (usada com o rebanho, que o IBGE informa para o município inteiro).
    mun = mun[["CD_MUN", "NM_MUN", "SIGLA_UF", "AREA_INT", "AREA_TOT", "geometry"]]
    mun = mun.rename(columns={"AREA_INT": "area_mun_km2", "AREA_TOT": "area_tot_km2"})
    mun["CD_MUN"] = mun["CD_MUN"].astype(str)
    return mun

# Recorte do PRODES pelos municípios (INPE x IBGE)
def recortar_prodes(mun):
    """Recorta os polígonos por município, processando um ano por vez."""
    saida = PROCESSED / "desmatamento_poligonos.parquet"
    if saida.exists():
        tqdm.write(f"{saida.name} já existe, reaproveitando (apague o arquivo para refazer).")
        return pd.read_parquet(saida)

    partes = []

    barra = tqdm(
        ANOS,
        desc="Recortando PRODES",
        unit="ano",
        position=1,
        leave=False,
        dynamic_ncols=True,
    )

    for ano in barra:
        barra.set_postfix(ano=ano)

        prodes = gpd.read_file(
            ARQ_PRODES,
            where=f"year = {ano}",
            columns=["year", "sub_class", "area_km"],
        ).to_crs(CRS_AREA)

        prodes["geometry"] = prodes.geometry.make_valid()

        pedacos = gpd.overlay(
            prodes,
            mun[["CD_MUN", "geometry"]],
            how="intersection",
            keep_geom_type=True,
        )

        pedacos["area_km2"] = pedacos.area / 1e6

        # Conferência da conservação da área após o recorte
        tqdm.write(
            f"{ano}: {len(prodes):>6} polígonos -> "
            f"{len(pedacos):>6} pedaços | "
            f"INPE {prodes['area_km'].sum():9.1f} km² | "
            f"recortado {pedacos['area_km2'].sum():9.1f} km²"
        )

        partes.append(pd.DataFrame(pedacos.drop(columns="geometry")))

    pedacos = pd.concat(partes, ignore_index=True).rename(
        columns={"year": "ano"}
    )

    pedacos["ano"] = pedacos["ano"].astype(int)
    pedacos.to_parquet(saida, index=False)

    return pedacos


# Indicadores do IBGE/SIDRA
def baixar_sidra(nome, tabela, variavel, filtro_extra):
    """Baixa e armazena localmente um indicador do SIDRA."""
    arquivo_bruto = RAW / "ibge" / f"sidra_{nome}.csv"
    if not arquivo_bruto.exists():
        url = (
            f"https://apisidra.ibge.gov.br/values/t/{tabela}"
            f"/n6/in%20n3%20{UFS_AMAZONIA_LEGAL}"
            f"/v/{variavel}/p/all{filtro_extra}"
        )
        tqdm.write(f"Baixando {nome} do SIDRA...")
        resposta = requests.get(url, timeout=300)
        resposta.raise_for_status()
        dados = resposta.json()
        # A primeira linha da resposta é o cabeçalho com a descrição das colunas
        pd.DataFrame(dados[1:]).to_csv(arquivo_bruto, index=False)

    bruto = pd.read_csv(arquivo_bruto, dtype=str)
    # D1C = código do município, D3C = ano, V = valor
    tabela_limpa = pd.DataFrame({
        "CD_MUN": bruto["D1C"],
        "ano": bruto["D3C"].astype(int),
        # O SIDRA usa símbolos como "-" ou "..." para dado ausente: viram NaN
        nome: pd.to_numeric(bruto["V"], errors="coerce"),
    })
    return tabela_limpa


# Painel município x ano
def montar_painel(mun, pedacos, indicadores):
    """Junta desmatamento e indicadores do IBGE em uma tabela município x ano."""
    desm = pedacos.groupby(["CD_MUN", "ano"], as_index=False)["area_km2"].sum()

    # Todos os municípios em todos os anos (inclusive os anos sem desmatamento)
    painel = mun.drop(columns="geometry").merge(
        pd.DataFrame({"ano": list(ANOS)}), how="cross"
    )
    painel = painel.merge(desm, on=["CD_MUN", "ano"], how="left", validate="one_to_one")
    # Sem polígono no ano = 0 km² MAPEADO pelo PRODES (não prova ausência de desmatamento)
    painel["area_km2"] = painel["area_km2"].fillna(0)
    painel["pct_area_mun"] = 100 * painel["area_km2"] / painel["area_mun_km2"]

    for nome, tabela in indicadores.items():
        painel = painel.merge(
            tabela, on=["CD_MUN", "ano"], how="left", validate="one_to_one"
        )
        tqdm.write(f"{nome}: {painel[nome].notna().sum()} de {len(painel)} linhas com valor")

    return painel.sort_values(["CD_MUN", "ano"]).reset_index(drop=True)


#  Tabela com um registro por município (para as perguntas e o ML)
def montar_indicadores_municipais(painel, ano_ini=2008, ano_fim=2025, anos_pib=(2008, 2021)):
    # 2008–2025: período do desmatamento e do rebanho.
    # 2008–2021: anos com PIB e população juntos (2010 fica de fora: ano de Censo).
    periodo = painel[painel["ano"].between(ano_ini, ano_fim)]
    base = periodo.groupby(
        ["CD_MUN", "NM_MUN", "SIGLA_UF", "area_mun_km2", "area_tot_km2"], as_index=False
    )["area_km2"].sum()
    base = base.rename(columns={"area_km2": "desm_km2_periodo"})
    # Desmatamento é só de dentro da Amazônia Legal, então divide pela área de dentro
    base["pct_desmatado_periodo"] = 100 * base["desm_km2_periodo"] / base["area_mun_km2"]

    def valor_no_ano(coluna, ano):
        return painel.loc[painel["ano"] == ano].set_index("CD_MUN")[coluna]

    base = base.set_index("CD_MUN")
    base["rebanho_inicio"] = valor_no_ano("rebanho_bovino", ano_ini)
    base["rebanho_fim"] = valor_no_ano("rebanho_bovino", ano_fim)
    # Rebanho é do município inteiro, então divide pela área TOTAL do município
    base["var_rebanho_por_km2"] = (
        base["rebanho_fim"] - base["rebanho_inicio"]
    ) / base["area_tot_km2"]
    base["densidade_rebanho_fim"] = base["rebanho_fim"] / base["area_tot_km2"]

    # PIB per capita calculado ano a ano, só nos anos com PIB e população.
    # Em 2010 não há estimativa de população, então a conta dá vazio e a média ignora.
    renda = painel[painel["ano"].between(*anos_pib)].copy()
    renda["pib_pc"] = renda["pib_mil_reais"] * 1000 / renda["populacao"]
    base["populacao_ref"] = renda.groupby("CD_MUN")["populacao"].mean()
    base["pib_per_capita_ref"] = renda.groupby("CD_MUN")["pib_pc"].mean()
    return base.reset_index()


# Malha leve para o mapa do dashboard
def salvar_geojson(mun):
    """Simplifica os contornos (~1 km de tolerância) para o mapa carregar rápido."""
    leve = mun[["CD_MUN", "geometry"]].to_crs("EPSG:4326")
    leve["geometry"] = leve.geometry.simplify(0.01, preserve_topology=True)
    leve.to_file(PROCESSED / "municipios.geojson", driver="GeoJSON")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    with tqdm(total=6, desc="Preparando dados", unit="etapa", position=0) as progresso:
        progresso.set_description("1/6 - Lendo municípios")
        mun = ler_municipios()
        progresso.update(1)

        progresso.set_description("2/6 - Recortando PRODES")
        pedacos = recortar_prodes(mun)
        tqdm.write(f"{len(pedacos):,} pedaços de polígonos")
        progresso.update(1)

        progresso.set_description("3/6 - Indicadores SIDRA")
        indicadores = {}
        with tqdm(
            INDICADORES_SIDRA.items(), desc="SIDRA", unit="indicador", position=1
        ) as barra_sidra:
            for nome, params in barra_sidra:
                barra_sidra.set_postfix_str(nome)
                indicadores[nome] = baixar_sidra(nome, *params)
        progresso.update(1)

        progresso.set_description("4/6 - Montando painel")
        painel = montar_painel(mun, pedacos, indicadores)
        painel.to_parquet(PROCESSED / "painel_municipio_ano.parquet", index=False)
        progresso.update(1)

        progresso.set_description("5/6 - Indicadores municipais")
        municipal = montar_indicadores_municipais(painel)
        municipal.to_parquet(PROCESSED / "municipios_indicadores.parquet", index=False)
        progresso.update(1)

        progresso.set_description("6/6 - Salvando malha")
        salvar_geojson(mun)
        progresso.update(1)
        progresso.set_description("Concluído")

    tqdm.write(
        f"\nPronto: painel com {len(painel):,} linhas e "
        f"{len(municipal)} municípios."
    )


if __name__ == "__main__":
    main()
