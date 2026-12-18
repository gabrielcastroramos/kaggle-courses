# Data foundations / Fundamentos de dados

🇬🇧 English | [🇧🇷 Português](#-português)

> Study notes on the concepts I am deepening: databases, version control, the five pillars of data science, BI and data architecture. These are conceptual notes: the hands-on work I have already done (SQL on BigQuery, pandas, modeling, visualization) is in [`courses/`](../courses) and [`competitions/`](../competitions).

---

## 🇬🇧 English

### 1. Databases

**Three levels of modeling**

| Level | What it is | Typical artifacts |
|---|---|---|
| Conceptual | What the business needs to store, independent of technology | Entity-Relationship Model (ERM) and Entity-Relationship Diagram (ERD) |
| Logical | Tables and their rules | Primary keys (PK), foreign keys (FK), data type of each column (`int`, `varchar`, `char`, `date`, `bool`...) |
| Physical | The model implemented in a real DBMS | Tables, indexes and storage in a database system, managed through a GUI |

**DBMS (Database Management System)**

| Family | Systems | GUI tools |
|---|---|---|
| Relational (SQL) | PostgreSQL, SQL Server, MySQL, Oracle Database | DBeaver, TablePlus, MySQL Workbench |
| Non-relational (NoSQL) | MongoDB, DynamoDB (AWS), Redis, Apache Cassandra | MongoDB Compass, AWS Console, Redis Insight |

Excel is **not** a DBMS.

### 2. Version control

- **Git**: tracks versions, supports branches, merges and conflict resolution.
- **GitHub**: hosts Git repositories.
- **Liquibase**: manages database changes. Changes are written as files, reviewed through Git and, once approved, applied to the database. It is the bridge between developers and the database.

### 3. The five pillars of data science

Collection → Cleaning → Modeling → Visualization → Deployment

| Pillar | Python | Other platforms |
|---|---|---|
| Collection | Scrapy (web scraping and extraction from HTML pages) | Power Query, Microsoft Fabric |
| Cleaning | pandas (transformation and ETL-style preparation) | Power Query, Databricks |
| Modeling | NumPy (numerical engine), scikit-learn (machine learning and predictive analytics), XGBoost (boosted decision trees, many weak models combined), spaCy (turns text into structured data), PyOD (anomaly detection), MLxtend (patterns and co-occurrences) | DAX (calculations in Power BI), Databricks |
| Visualization | matplotlib (flexible, more work), seaborn (less flexible, faster to build) | Power BI, Tableau, Grafana |
| Deployment | The Python ecosystem in general | Microsoft Fabric, Databricks |

### 4. Platforms

- **Databricks**: data lakehouse and machine learning platform; covers cleaning and modeling.
- **Microsoft Fabric**: Microsoft's end-to-end analytics environment; covers all five pillars. Power BI is part of it.
- **Power BI**: visualization and business intelligence tool.
  - **Power Query**: the ETL engine (Extract, Transform, Load): gets data from a source, cleans it and loads it.
  - **Dimension tables** (`dClientes`, `dCalendario`...): descriptive data that changes rarely, such as registries and calendars.
  - **Fact tables** (`fVendas`, `fAtendimentos`...): records of events that happened.
  - **DAX** (Data Analysis Expressions): the formula language of Power BI and Excel; it computes measures and calculated columns over the model that links fact and dimension tables.
  - **Dashboards**: interactive reports built on top of the model.
- **Tableau** (Salesforce): specialized in visualization, fast on very large datasets. Trade-offs: high cost, and data preparation is a separate product (Tableau Prep); it is built for the visualization pillar, not the whole pipeline.
- **Grafana**: open-source visualization, BI and monitoring. Strengths: plugins, full customization, access control. Trade-offs: steeper learning curve; it does not store data, it queries the data sources.
  - **Prometheus**: a time-series database (TSDB) built to continuously collect large volumes of time-stamped metrics for live monitoring. It is not a general-purpose CRUD database.

### 5. Security and integration

- **RLS (Row-Level Security)**: restricts which rows each user can see, according to their role.
- **API (Application Programming Interface)**: how systems talk to each other (a website and its database, Grafana and Prometheus), with authentication controlling access.
- **MCP (Model Context Protocol)**: connection and rules that let an AI agent work with a system.

### 6. Data architecture

| | OLTP (Online Transaction Processing) | OLAP (Online Analytical Processing) |
|---|---|---|
| Purpose | Keeps the system running right now (SQL and NoSQL operational databases) | Stores history for analysis: understand the past to predict the future |

OLAP storage structures:

- **Data Warehouse**: clean, structured, curated data (numbers and specifications of systems).
- **Data Lake**: any kind of data, raw and unorganized (logs, audio, video).
- **Data Lakehouse**: unites both, relating raw and curated data for more reliable, robust analysis. Example: the speed of a Formula 1 car (warehouse) together with the driver's radio conversation with the team (lake).

---

## 🇧🇷 Português

> Anotações de estudo sobre os conceitos que estou aprofundando: bancos de dados, controle de versão, os cinco pilares da ciência de dados, BI e arquitetura de dados. São notas conceituais: o trabalho prático que já fiz (SQL no BigQuery, pandas, modelagem, visualização) está em [`courses/`](../courses) e [`competitions/`](../competitions).

### 1. Banco de dados

**Três níveis de modelagem**

| Nível | O que é | Artefatos típicos |
|---|---|---|
| Conceitual | O que o negócio precisa guardar, independente de tecnologia | Modelo Entidade-Relacionamento (MER) e Diagrama Entidade-Relacionamento (DER) |
| Lógico | As tabelas e suas regras | Chave primária (PK), chave estrangeira (FK), tipo de cada coluna (`int`, `varchar`, `char`, `date`, `bool`...) |
| Físico | O modelo implementado em um SGBD de verdade | Tabelas, índices e armazenamento em um sistema gerenciador, operado por uma interface gráfica |

**SGBD (Sistema de Gerenciamento de Banco de Dados)**

| Família | Sistemas | Interfaces gráficas |
|---|---|---|
| Relacional (SQL) | PostgreSQL, SQL Server, MySQL, Oracle Database | DBeaver, TablePlus, MySQL Workbench |
| Não relacional (NoSQL) | MongoDB, DynamoDB (AWS), Redis, Apache Cassandra | MongoDB Compass, Console da AWS, Redis Insight |

O Excel **não** é um SGBD.

### 2. Controle de versão (VCS)

- **Git**: controla versões, permite branches (galhos), merge e resolução de conflitos.
- **GitHub**: hospeda repositórios Git.
- **Liquibase**: gerencia as mudanças do banco. As alterações são escritas em arquivos, conferidas pelo Git e, depois de aprovadas, aplicadas no banco. É a ponte entre a pessoa desenvolvedora e o banco de dados.

### 3. Os cinco pilares da ciência de dados

Coleta → Limpeza → Modelagem → Visualização → Implantação

| Pilar | Python | Outras plataformas |
|---|---|---|
| Coleta | Scrapy (raspagem e extração de dados de páginas HTML) | Power Query, Microsoft Fabric |
| Limpeza | pandas (transformação e preparação no estilo ETL) | Power Query, Databricks |
| Modelagem | NumPy (motor matemático), scikit-learn (machine learning e análises preditivas), XGBoost (árvores de decisão com boosting, vários modelos combinados), spaCy (transforma texto em dados estruturados), PyOD (detecção de anomalias), MLxtend (padrões e coocorrências) | DAX (cálculos no Power BI), Databricks |
| Visualização | matplotlib (gráficos mais livres e mais trabalhosos), seaborn (menos livre, mais rápido de montar) | Power BI, Tableau, Grafana |
| Implantação | O ecossistema Python em geral | Microsoft Fabric, Databricks |

### 4. Plataformas

- **Databricks**: plataforma de data lakehouse e machine learning; atua na limpeza e na modelagem.
- **Microsoft Fabric**: ambiente completo da Microsoft para análise de dados; cobre os cinco pilares. O Power BI faz parte dele.
- **Power BI**: ferramenta de visualização e business intelligence.
  - **Power Query**: o motor de ETL (Extract, Transform, Load): obtém dados de uma fonte, limpa e carrega.
  - **Tabelas dimensão** (`dClientes`, `dCalendario`...): dados descritivos que mudam pouco, como cadastros e calendário.
  - **Tabelas fato** (`fVendas`, `fAtendimentos`...): registros de acontecimentos.
  - **DAX** (Data Analysis Expressions): linguagem de fórmulas do Power BI e do Excel; calcula medidas e colunas calculadas sobre o modelo que liga as tabelas fato e dimensão.
  - **Dashboards**: relatórios interativos construídos sobre o modelo.
- **Tableau** (Salesforce): especializado em visualização, rápido em bases gigantes. Contrapontos: custo alto, e a preparação de dados é um produto à parte (Tableau Prep); foi feito para o pilar de visualização, não para o pipeline inteiro.
- **Grafana**: visualização, BI e monitoramento de código aberto. Pontos fortes: plugins, personalização total, controle de acesso. Contrapontos: curva de aprendizado maior; não guarda os dados, consulta as fontes.
  - **Prometheus**: banco de séries temporais (TSDB) feito para coletar continuamente grande volume de métricas com marca de tempo, para acompanhamento ao vivo. Não é um banco CRUD de uso geral.

### 5. Segurança e integração

- **RLS (Row-Level Security)**: restringe quais linhas cada pessoa pode ver, conforme o cargo.
- **API (Application Programming Interface)**: como os sistemas conversam entre si (um site e seu banco, o Grafana e o Prometheus), com autenticação controlando o acesso.
- **MCP (Model Context Protocol)**: conexão e regras para um agente de IA atuar em um sistema.

### 6. Arquitetura de dados

| | OLTP (Online Transaction Processing) | OLAP (Online Analytical Processing) |
|---|---|---|
| Finalidade | Mantém o sistema funcionando agora (bancos operacionais SQL e NoSQL) | Guarda o histórico para análise: entender o passado para prever o futuro |

Estruturas de armazenamento OLAP:

- **Data Warehouse**: dados limpos, estruturados e tratados (números e especificações de sistemas).
- **Data Lake**: qualquer tipo de dado, bruto e desorganizado (logs, áudios, vídeos).
- **Data Lakehouse**: une os dois e relaciona dados brutos e tratados, para análises mais confiáveis e robustas. Exemplo: a velocidade de um carro de Fórmula 1 (warehouse) junto com a conversa do piloto com a equipe (lake).
