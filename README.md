# Desmatamento na Amazônia Legal

Projeto de Ciência de Dados voltado à análise geoespacial e socioeconômica do desmatamento na Amazônia Legal, utilizando dados públicos do Instituto Nacional de Pesquisas Espaciais (INPE) e do Instituto Brasileiro de Geografia e Estatística (IBGE).

O projeto integra dados de desmatamento, pecuária e indicadores econômicos municipais, aplicando técnicas de processamento de dados geoespaciais, análise estatística e aprendizado de máquina. Os resultados podem ser explorados por meio de um notebook de análise e de um dashboard interativo desenvolvido com Streamlit.

## Visão geral

- Coleta e integração de dados públicos de diferentes fontes;
- Processamento de mais de 835 mil polígonos de desmatamento;
- Análise de 773 municípios da Amazônia Legal;
- Dados de desmatamento entre 2008 e 2025;
- Análise exploratória e testes estatísticos;
- Identificação de perfis municipais utilizando K-Means;
- Dashboard interativo com mapas, gráficos, indicadores e filtros.

## Fontes de dados

| Fonte                                               | Dados utilizados                                   |
| --------------------------------------------------- | -------------------------------------------------- |
| [INPE / PRODES](https://terrabrasilis.dpi.inpe.br/) | Polígonos de desmatamento anual                    |
| [IBGE](https://www.ibge.gov.br/)                    | Malha territorial dos municípios da Amazônia Legal |
| [IBGE / SIDRA](https://sidra.ibge.gov.br/)          | Rebanho bovino, PIB municipal e população          |

## Estrutura do projeto

```text
.
├── data/
│   ├── raw/                   # Dados brutos
│   └── processed/             # Dados processados
├── notebooks/
│   └── analise.ipynb          # Notebook de análise
├── scripts/
│   ├── download_data.py       # Download das bases
│   ├── preparar_dados.py      # Processamento e integração
│   └── audit_prodes.py        # Auditoria dos dados do PRODES
├── app.py                     # Dashboard interativo
├── setup.sh                   # Configuração do ambiente
├── environment-dev.yml        # Dependências do projeto pelo conda
├── requirements.txt           # Dependências do projeto
├── .gitignore
└── README.md
```

Os dados brutos não são disponibilizados diretamente no repositório devido ao seu volume. Os scripts fornecidos permitem obter as bases necessárias e reproduzir o processamento realizado no projeto.

## Configuração do ambiente e preparação dos dados

### Pré-requisitos

- Git;
- Conda (Anaconda ou Miniconda);
- Terminal com suporte a Bash;
- Conexão com a internet.

Todos os comandos devem ser executados a partir da pasta raiz do projeto.

### 1. Criar o ambiente

Execute o script de configuração para criar o ambiente Conda `amazon_risk`:

```bash
bash setup.sh
```

### 2. Ativar o ambiente

```bash
conda activate amazon_risk
```

### 3. Realizar o download dos dados

```bash
python scripts/download_data.py
```

Os dados brutos serão armazenados no diretório `data/raw/`.

### 4. Processar e integrar os dados

Após a conclusão dos downloads, execute:

```bash
python scripts/preparar_dados.py
```

Esse script realiza o processamento e a integração das bases, gerando os arquivos utilizados pelo notebook e pelo dashboard no diretório `data/processed/`.

Essas etapas precisam ser realizadas apenas na configuração inicial ou quando houver necessidade de atualizar as bases de dados.

## Notebook de análise

Com os dados preparados e o ambiente `amazon_risk` ativo, execute:

```bash
jupyter lab notebooks/analise.ipynb
```

O notebook reúne as análises exploratórias, os testes estatísticos, as perguntas de pesquisa e a aplicação do algoritmo K-Means.

A execução completa do notebook também gera os perfis municipais utilizados na visualização dos agrupamentos no dashboard.

## Executando o dashboard

O dashboard pode ser executado localmente utilizando um ambiente virtual Python.

Certifique-se de que os arquivos necessários estejam disponíveis no diretório `data/processed/`. Caso contrário, realize anteriormente as etapas de download e preparação dos dados e execute o notebook para gerar os perfis municipais.

### 1. Criar um ambiente virtual

```bash
python -m venv .venv
```

### 2. Ativar o ambiente virtual

**Linux/macOS:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 4. Executar a aplicação

```bash
streamlit run app.py
```

O dashboard estará disponível no navegador, normalmente em [http://localhost:8501](http://localhost:8501).

Outra alternativa é acessá-lo online, no link: [desmatamento-amazonia-legal-8zdyvjwewx7tkwemwgzlu2.streamlit.app](https://desmatamento-amazonia-legal-8zdyvjwewx7tkwemwgzlu2.streamlit.app/)

Caso o ambiente Conda `amazon_risk` já esteja configurado com as dependências necessárias, também é possível utilizá-lo diretamente para executar a aplicação, sem criar um novo ambiente virtual.

## Tecnologias utilizadas

- **Python** — linguagem principal;
- **Pandas e NumPy** — manipulação e análise de dados;
- **GeoPandas e Shapely** — processamento geoespacial;
- **SciPy** — análise estatística;
- **Scikit-learn** — aprendizado de máquina;
- **Matplotlib e Seaborn** — visualização de dados;
- **Plotly** — visualizações interativas;
- **Streamlit** — desenvolvimento do dashboard;
- **Jupyter Notebook** — análise e experimentação.

## Contexto acadêmico

Projeto desenvolvido como trabalho final da disciplina de Ferramentas para Data Science.

**Universidade Federal de São João del-Rei — UFSJ**
Departamento de Ciência da Computação — DCOMP
2026
