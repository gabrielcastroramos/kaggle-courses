# Kaggle Courses & Competitions

🇬🇧 English | [🇧🇷 Português](#-português)

---

## 🇬🇧 English

My learning path in data, organized around **databases** and the **five pillars of data science** (collection, cleaning, modeling, visualization, deployment). It includes the **17 Kaggle Learn courses** I completed, from *Intro to Programming* to *Advanced SQL*, and the **13 Kaggle competitions** I entered, with **1st place in 3 of them**.

> The write-ups are in **Brazilian Portuguese**. Code and technical terms are kept in English.

### 🧭 Focus areas

I am deepening these topics, which are the core of my profile (concept notes in [`concepts/data-foundations.md`](concepts/data-foundations.md)):

- **Databases:** conceptual (ERM/ERD), logical (tables, PK, FK, data types) and physical modeling; relational DBMS (PostgreSQL, SQL Server, MySQL, Oracle) and NoSQL (MongoDB, DynamoDB, Redis, Cassandra).
- **Version control:** Git and GitHub, and Liquibase for database change management.
- **BI and analytics:** Power BI (Power Query, dimension and fact tables, DAX, dashboards), Microsoft Fabric, Tableau and Grafana.
- **Data architecture:** OLTP vs OLAP; Data Warehouse, Data Lake and Data Lakehouse; RLS, APIs and MCP.

### 🛠️ Hands-on so far, by pillar

| Pillar | What I have done | Tools |
|---|---|---|
| Collection | SQL queries on large public datasets (crime, pollution, education, taxi trips, Stack Overflow, Hacker News); geocoding | SQL, Google BigQuery |
| Cleaning | Missing values, scaling, dates, character encodings, inconsistent text | pandas |
| Modeling | Regression, classification, time series, deep learning, computer vision, reinforcement learning; model explainability | scikit-learn, XGBoost, LightGBM, Optuna, TensorFlow/Keras, PyTorch, SHAP |
| Visualization | Statistical charts and maps | matplotlib, seaborn, folium, GeoPandas |
| Deployment | Version control and public, reproducible notebooks; BI platforms are next | Git, GitHub, Kaggle Notebooks |

### 🏆 Competition highlights

| Competition | Result | Metric (higher is better unless noted) |
|---|---|---|
| [smoker or NOP](competitions/Smoker_or_No/Smoker_or_No.txt) | 🥇 **1st of 9** | ROC AUC 0.87545 (private) |
| [TJ CV Club: Closet Classifier](competitions/Closet_Classifier/Closet_Classifier.txt) | 🥇 **1st of 7** | accuracy 0.96460 (private) |
| [Casagrande 2026B - nanoGPT](competitions/Casagrande_2026B/Casagrande_2026B.txt) | 🥇 **1st of 17** | composite score 92.24462 |
| [Digit Recognizer](competitions/Digit_Recognizer/Digit_Recognizer.txt) | CNN with augmentation | accuracy 0.99457 |
| [House Prices](competitions/House_Prices/House_Prices.txt) | blend of XGBoost and Lasso | RMSE of log price 0.11940 (lower is better) |
| [Store Sales](competitions/Store_Sales/Store_Sales.txt) | hybrid forecasting, 16 XGBoosts with lags | RMSLE 0.39539 (lower is better) |

All results, in a table: [`data/competition_results.csv`](data/competition_results.csv).

### 📚 Courses

| # | Course | Main pillar | Write-up |
|---|---|---|---|
| 01 | Intro to Programming | Foundations | [read](courses/01_Intro_to_Programming/Conclusoes_e_Aprendizados.txt) |
| 02 | Python | Foundations | [read](courses/02_Python/Conclusoes_e_Aprendizados.txt) |
| 03 | Intro to Machine Learning | Modeling | [read](courses/03_Intro_to_Machine_Learning/Conclusoes_e_Aprendizados.txt) |
| 04 | Pandas | Cleaning | [read](courses/04_Pandas/Conclusoes_e_Aprendizados.txt) |
| 05 | Intermediate Machine Learning | Modeling | [read](courses/05_Intermediate_Machine_Learning/Conclusoes_e_Aprendizados.txt) |
| 06 | Feature Engineering | Modeling | [read](courses/06_Feature_Engineering/Conclusoes_e_Aprendizados.txt) |
| 07 | Data Visualization | Visualization | [read](courses/07_Data_Visualization/Conclusoes_e_Aprendizados.txt) |
| 08 | Data Cleaning | Cleaning | [read](courses/08_Data_Cleaning/Conclusoes_e_Aprendizados.txt) |
| 09 | Intro to SQL | Databases / Collection | [read](courses/09_Intro_to_SQL/Conclusoes_e_Aprendizados.txt) |
| 10 | Machine Learning Explainability | Modeling | [read](courses/10_Machine_Learning_Explainability/Conclusoes_e_Aprendizados.txt) |
| 11 | Time Series | Modeling | [read](courses/11_Time_Series/Conclusoes_e_Aprendizados.txt) |
| 12 | Intro to Deep Learning | Modeling | [read](courses/12_Intro_to_Deep_Learning/Conclusoes_e_Aprendizados.txt) |
| 13 | Computer Vision | Modeling | [read](courses/13_Computer_Vision/Conclusoes_e_Aprendizados.txt) |
| 14 | Intro to Game AI and Reinforcement Learning | Modeling | [read](courses/14_Intro_to_Game_AI_and_Reinforcement_Learning/Conclusoes_e_Aprendizados.txt) |
| 15 | Geospatial Analysis | Visualization / Collection | [read](courses/15_Geospatial_Analysis/Conclusoes_e_Aprendizados.txt) |
| 16 | Intro to AI Ethics | Responsible AI | [read](courses/16_Intro_to_AI_Ethics/Conclusoes_e_Aprendizados.txt) |
| 17 | Advanced SQL | Databases / Collection | [read](courses/17_Advanced_SQL/Conclusoes_e_Aprendizados.txt) |

### 🗂️ Repository layout

```
concepts/       study notes: databases, version control, the five pillars, BI, data architecture
courses/        one folder per course, with the final write-up
competitions/   one folder per competition: report, discussion posts, final code
data/           competition_results.csv (best result of each competition)
notebooks/      a notebook and a small utility script that load the results table
```

Competition data, submission files and large backups are **not** included, out of respect for each competition's rules.

### 🔗 Links

- LinkedIn: <https://www.linkedin.com/in/gabriel-castro-ramos/>
- Kaggle profile: <https://www.kaggle.com/gabrielcastroramos>
- Kaggle write-up (PT-BR and EN), *What I learned by completing every Kaggle Learn course*: <https://kaggle.com/writeups/gabrielcastroramos/o-que-aprendi-ao-zerar-os-cursos-do-kaggle-learn>

---

## 🇧🇷 Português

Minha trajetória em dados, organizada em torno de **bancos de dados** e dos **cinco pilares da ciência de dados** (coleta, limpeza, modelagem, visualização e implantação). Reúne os **17 cursos do Kaggle Learn** que concluí, de *Intro to Programming* a *Advanced SQL*, e as **13 competições do Kaggle** que disputei, com o **1º lugar em 3 delas**.

> Os documentos estão em **português do Brasil**. O código e os termos técnicos ficam em inglês.

### 🧭 Áreas de foco

Estou aprofundando estes temas, que são o centro do meu perfil (notas de conceitos em [`concepts/data-foundations.md`](concepts/data-foundations.md)):

- **Bancos de dados:** modelagem conceitual (MER/DER), lógica (tabelas, PK, FK, tipos de dados) e física; SGBDs relacionais (PostgreSQL, SQL Server, MySQL, Oracle) e NoSQL (MongoDB, DynamoDB, Redis, Cassandra).
- **Controle de versão:** Git e GitHub, e Liquibase para gerenciar mudanças no banco.
- **BI e análise:** Power BI (Power Query, tabelas dimensão e fato, DAX, dashboards), Microsoft Fabric, Tableau e Grafana.
- **Arquitetura de dados:** OLTP x OLAP; Data Warehouse, Data Lake e Data Lakehouse; RLS, APIs e MCP.

### 🛠️ O que já fiz na prática, por pilar

| Pilar | O que fiz | Ferramentas |
|---|---|---|
| Coleta | Consultas SQL em grandes bases públicas (crimes, poluição, educação, corridas de táxi, Stack Overflow, Hacker News); geocodificação | SQL, Google BigQuery |
| Limpeza | Valores ausentes, escalas, datas, codificação de caracteres, textos inconsistentes | pandas |
| Modelagem | Regressão, classificação, séries temporais, deep learning, visão computacional, aprendizado por reforço; explicabilidade de modelos | scikit-learn, XGBoost, LightGBM, Optuna, TensorFlow/Keras, PyTorch, SHAP |
| Visualização | Gráficos estatísticos e mapas | matplotlib, seaborn, folium, GeoPandas |
| Implantação | Controle de versão e notebooks públicos e reproduzíveis; plataformas de BI são o próximo passo | Git, GitHub, Kaggle Notebooks |

### 🏆 Destaques das competições

| Competição | Resultado | Métrica (maior é melhor, salvo indicação) |
|---|---|---|
| [smoker or NOP](competitions/Smoker_or_No/Smoker_or_No.txt) | 🥇 **1º de 9** | ROC AUC 0.87545 (privado) |
| [TJ CV Club: Closet Classifier](competitions/Closet_Classifier/Closet_Classifier.txt) | 🥇 **1º de 7** | acurácia 0.96460 (privado) |
| [Casagrande 2026B - nanoGPT](competitions/Casagrande_2026B/Casagrande_2026B.txt) | 🥇 **1º de 17** | placar composto 92.24462 |
| [Digit Recognizer](competitions/Digit_Recognizer/Digit_Recognizer.txt) | CNN com augmentation | acurácia 0.99457 |
| [House Prices](competitions/House_Prices/House_Prices.txt) | combinação de XGBoost e Lasso | RMSE do log do preço 0.11940 (menor é melhor) |
| [Store Sales](competitions/Store_Sales/Store_Sales.txt) | previsão híbrida, 16 XGBoosts com lags | RMSLE 0.39539 (menor é melhor) |

Todos os resultados, em tabela: [`data/competition_results.csv`](data/competition_results.csv).

### 📚 Cursos

A lista de cursos, com o pilar principal de cada um, está na seção em inglês acima; os links levam aos mesmos documentos em português.

### 🗂️ Organização do repositório

```
concepts/       notas de estudo: bancos de dados, controle de versão, os cinco pilares, BI, arquitetura de dados
courses/        uma pasta por curso, com o documento final
competitions/   uma pasta por competição: relatório, posts da discussão, código final
data/           competition_results.csv (melhor resultado de cada competição)
notebooks/      um notebook e um script utilitário que carregam a tabela de resultados
```

Os dados das competições, os arquivos de envio e os backups grandes **não** estão incluídos, em respeito às regras de cada competição.

### 🔗 Links

- LinkedIn: <https://www.linkedin.com/in/gabriel-castro-ramos/>
- Perfil no Kaggle: <https://www.kaggle.com/gabrielcastroramos>
- Writeup no Kaggle (PT-BR e inglês), *O que aprendi ao concluir todos os cursos do Kaggle Learn*: <https://kaggle.com/writeups/gabrielcastroramos/o-que-aprendi-ao-zerar-os-cursos-do-kaggle-learn>

---

Licença / License: [MIT](LICENSE)
