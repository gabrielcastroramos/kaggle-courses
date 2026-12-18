# Kaggle Courses & Competitions

🇬🇧 English | [🇧🇷 Português](#-português)

---

## 🇬🇧 English

A complete record of my study path through the **17 Kaggle Learn courses**, from *Intro to Programming* to *Advanced SQL*, plus the **13 Kaggle competitions** I entered along the way. Every course has a write-up with what was done, the problems found, what was learned and a plain-language summary. Every competition has a report with the data, the versions, the scores and the lessons.

> The write-ups are in **Brazilian Portuguese**. Code and technical terms are kept in English.

### Highlights

| Competition | Result | Metric (higher is better unless noted) |
|---|---|---|
| [smoker or NOP](competitions/Smoker_or_No/Smoker_or_No.txt) | 🥇 **1st of 9** | ROC AUC 0.87545 (private) |
| [TJ CV Club: Closet Classifier](competitions/Closet_Classifier/Closet_Classifier.txt) | 🥇 **1st of 7** | accuracy 0.96460 (private) |
| [Casagrande 2026B - nanoGPT](competitions/Casagrande_2026B/Casagrande_2026B.txt) | 🥇 **1st of 17** | composite score 92.24462 |
| [Digit Recognizer](competitions/Digit_Recognizer/Digit_Recognizer.txt) | CNN with augmentation | accuracy 0.99457 |
| [House Prices](competitions/House_Prices/House_Prices.txt) | blend of XGBoost and Lasso | RMSE of log price 0.11940 (lower is better) |
| [Store Sales](competitions/Store_Sales/Store_Sales.txt) | hybrid forecasting, 16 XGBoosts with lags | RMSLE 0.39539 (lower is better) |

All results, in a table: [`data/competition_results.csv`](data/competition_results.csv).

### Courses

| # | Course | Write-up |
|---|---|---|
| 01 | Intro to Programming | [read](courses/01_Intro_to_Programming/Conclusoes_e_Aprendizados.txt) |
| 02 | Python | [read](courses/02_Python/Conclusoes_e_Aprendizados.txt) |
| 03 | Intro to Machine Learning | [read](courses/03_Intro_to_Machine_Learning/Conclusoes_e_Aprendizados.txt) |
| 04 | Pandas | [read](courses/04_Pandas/Conclusoes_e_Aprendizados.txt) |
| 05 | Intermediate Machine Learning | [read](courses/05_Intermediate_Machine_Learning/Conclusoes_e_Aprendizados.txt) |
| 06 | Feature Engineering | [read](courses/06_Feature_Engineering/Conclusoes_e_Aprendizados.txt) |
| 07 | Data Visualization | [read](courses/07_Data_Visualization/Conclusoes_e_Aprendizados.txt) |
| 08 | Data Cleaning | [read](courses/08_Data_Cleaning/Conclusoes_e_Aprendizados.txt) |
| 09 | Intro to SQL | [read](courses/09_Intro_to_SQL/Conclusoes_e_Aprendizados.txt) |
| 10 | Machine Learning Explainability | [read](courses/10_Machine_Learning_Explainability/Conclusoes_e_Aprendizados.txt) |
| 11 | Time Series | [read](courses/11_Time_Series/Conclusoes_e_Aprendizados.txt) |
| 12 | Intro to Deep Learning | [read](courses/12_Intro_to_Deep_Learning/Conclusoes_e_Aprendizados.txt) |
| 13 | Computer Vision | [read](courses/13_Computer_Vision/Conclusoes_e_Aprendizados.txt) |
| 14 | Intro to Game AI and Reinforcement Learning | [read](courses/14_Intro_to_Game_AI_and_Reinforcement_Learning/Conclusoes_e_Aprendizados.txt) |
| 15 | Geospatial Analysis | [read](courses/15_Geospatial_Analysis/Conclusoes_e_Aprendizados.txt) |
| 16 | Intro to AI Ethics | [read](courses/16_Intro_to_AI_Ethics/Conclusoes_e_Aprendizados.txt) |
| 17 | Advanced SQL | [read](courses/17_Advanced_SQL/Conclusoes_e_Aprendizados.txt) |

### Repository layout

```
courses/        one folder per course, with the final write-up
competitions/   one folder per competition: report, discussion posts, final code
data/           competition_results.csv (best result of each competition)
```

Competition data, submission files and large backups are **not** included, out of respect for each competition's rules.

### Tools

Python · pandas · scikit-learn · XGBoost · LightGBM · Optuna · TensorFlow/Keras · PyTorch · stable-baselines3 · GeoPandas · folium · SQL (Google BigQuery) · Kaggle Notebooks (CPU, GPU T4 x2)

### Links

- Kaggle profile: <https://www.kaggle.com/gabrielcastroramos>

---

## 🇧🇷 Português

Registro completo da minha trilha pelos **17 cursos do Kaggle Learn**, de *Intro to Programming* a *Advanced SQL*, e das **13 competições do Kaggle** que disputei no caminho. Cada curso tem um documento com o que foi feito, os problemas encontrados, o que foi aprendido e um resumo em linguagem normal. Cada competição tem um relatório com os dados, as versões, as pontuações e os aprendizados.

> Os documentos estão em **português do Brasil**. O código e os termos técnicos ficam em inglês.

### Destaques

| Competição | Resultado | Métrica (maior é melhor, salvo indicação) |
|---|---|---|
| [smoker or NOP](competitions/Smoker_or_No/Smoker_or_No.txt) | 🥇 **1º de 9** | ROC AUC 0.87545 (privado) |
| [TJ CV Club: Closet Classifier](competitions/Closet_Classifier/Closet_Classifier.txt) | 🥇 **1º de 7** | acurácia 0.96460 (privado) |
| [Casagrande 2026B - nanoGPT](competitions/Casagrande_2026B/Casagrande_2026B.txt) | 🥇 **1º de 17** | placar composto 92.24462 |
| [Digit Recognizer](competitions/Digit_Recognizer/Digit_Recognizer.txt) | CNN com augmentation | acurácia 0.99457 |
| [House Prices](competitions/House_Prices/House_Prices.txt) | combinação de XGBoost e Lasso | RMSE do log do preço 0.11940 (menor é melhor) |
| [Store Sales](competitions/Store_Sales/Store_Sales.txt) | previsão híbrida, 16 XGBoosts com lags | RMSLE 0.39539 (menor é melhor) |

Todos os resultados, em tabela: [`data/competition_results.csv`](data/competition_results.csv).

### Cursos

A lista de cursos está na seção em inglês acima; os links levam aos mesmos documentos em português.

### Organização do repositório

```
courses/        uma pasta por curso, com o documento final
competitions/   uma pasta por competição: relatório, posts da discussão, código final
data/           competition_results.csv (melhor resultado de cada competição)
```

Os dados das competições, os arquivos de envio e os backups grandes **não** estão incluídos, em respeito às regras de cada competição.

### Ferramentas

Python · pandas · scikit-learn · XGBoost · LightGBM · Optuna · TensorFlow/Keras · PyTorch · stable-baselines3 · GeoPandas · folium · SQL (Google BigQuery) · Kaggle Notebooks (CPU, GPU T4 x2)

### Links

- Perfil no Kaggle: <https://www.kaggle.com/gabrielcastroramos>

---

Licença / License: [MIT](LICENSE)
