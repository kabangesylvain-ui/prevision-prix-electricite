# ⚡ Prévision du prix de l’électricité sur le marché de gros britannique (N2EX GB)

> **Projet de contrôle continu — Analyse de Séries Temporelles — Master 2 Big Data & Data Science — Horizon University**  
> *Enseignante : Dr. Ameny Rjiba · Présentation : 20 janvier 2027*

**Auteurs :** KAYUMBA KABESE Martin · KABANGE MBUYA Sylvain

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-3B7EA1?style=for-the-badge)](https://www.statsmodels.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

🔗 **Dépôt GitHub :** [kabangesylvain-ui/prevision-prix-electricite](https://github.com/kabangesylvain-ui/prevision-prix-electricite)

---

## 📑 Table des Matières

1. [🎯 Objectif](#-objectif)
2. [📖 Description du Projet](#-description-du-projet)
3. [✨ Avantages du Projet](#-avantages-du-projet)
4. [🏗️ Architecture & Organisation](#️-architecture--organisation)
5. [🤖 Modèles & Méthodes](#-modèles--méthodes)
6. [📊 Données & Protocole](#-données--protocole)
7. [🏆 Résultats](#-résultats)
8. [📸 Galerie & Analyse Détaillée des Images](#-galerie--analyse-détaillée-des-images)
9. [⚠️ Limites](#️-limites)
10. [🚀 Exécution](#-exécution)
11. [📚 Références](#-références)
12. [👨‍💻 Auteurs](#-auteurs)

---

## 🎯 Objectif

Prévoir le **prix de gros de l’électricité du marché day-ahead (marché du lendemain) N2EX GB** sur un horizon de **30 jours**, avec trois familles de méthodes, puis les comparer par la **MAE** selon un test équitable :

| Famille | Méthodes |
|---|---|
| **Références** (points de départ à battre) | Naive, Seasonal Naive (7 jours) |
| **Statistique** | Holt-Winters |
| **Arbres** | Random Forest, XGBoost |
| **Deep learning** | LSTM |

---

## 📖 Description du Projet

Ce projet académique (M2 Big Data & Data Science — Horizon University) porte sur l’analyse et la prévision d’une série temporelle réelle issue du secteur de l’énergie : les **prix de gros de l’électricité du marché day-ahead N2EX GB**, publiés par Nord Pool via le portail NESO (National Energy System Operator).

Le travail couvre l’ensemble du pipeline de science des données :

- **Nettoyage et préparation** d’un fichier horaire de 45 553 observations,
- **Agrégation journalière** (1 897 jours),
- **Analyse exploratoire** complète : statistiques descriptives, détection d’outliers, décomposition, périodogramme, ACF/PACF, tests de stationnarité ADF et KPSS,
- **Modélisation** avec 6 approches différentes (Naive, Seasonal Naive, Holt-Winters, Random Forest, XGBoost, LSTM),
- **Protocole de test équitable** : même série, même horizon de 30 jours, aucune fuite d’information, aucun réglage sur le test,
- **Évaluation** par MAE (métrique principale), RMSE et MAPE,
- **Analyse des résidus** et **test de robustesse** sur 4 fenêtres consécutives de 30 jours.

---

## ✨ Avantages du Projet

| Avantage | Bénéfice pour un recruteur / utilisateur |
| :--- | :--- |
| **Protocole rigoureux** | Test équitable (pas de fuite d’information), validation séparée, graines aléatoires fixées |
| **Diversité des méthodes** | Références, statistique, arbres, deep learning comparés sur les mêmes données |
| **Reproductibilité** | Copie du fichier `Nord_Pool.csv` fournie, notebook avec sorties intégrées |
| **Analyse critique** | Démonstration explicite d’une fuite d’information évitée (RF 79,20 → 15,97 MAE si fuite) |
| **Robustesse** | Validation croisée glissante sur 4 fenêtres de 30 jours |
| **Explicabilité** | Holt-Winters meilleur modèle statistique, solide et interprétable |
| **Documentation complète** | README structuré, images annotées, conclusions générées à partir des résultats |

---

## 🏗️ Architecture & Organisation

```text
prevision-prix-electricite/
├── Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb   # Notebook complet avec sorties
├── Nord_Pool.csv                                        # Données brutes (copie 02/12/2026)
├── README.md                                            # Documentation du projet
├── image/                                               # Captures et graphiques du notebook
│   ├── visualisation.png
│   ├── decomposition.png
│   ├── saisonnalite.png
│   ├── periodogramme.png
│   ├── autocoloration.png
│   ├── DFE.png
│   ├── reference.png
│   ├── Holt-Winters.png
│   ├── RandomForest.png
│   ├── LSTM.png
│   ├── evaluation.png
│   ├── Comparaison.png
│   └── Analyse_résidus.png
└── Presentation_Prevision_prix_electricite_N2EX_GB.pptx # Présentation orale (10 min)
```
🤖 Modèles & Méthodes
Famille	Modèle	Rôle
Référence	Naive	Dernière valeur observée comme prévision
Référence	Seasonal Naive (7 j)	Valeur de la même semaine précédente
Statistique	Holt-Winters	Tendances + saisonnalité hebdomadaire
Arbres	Random Forest	Prévision récursive à partir de décalages (lags)
Arbres	XGBoost	Gradient boosting sur lags, prévision récursive
Deep learning	LSTM	Réseau récurrent, variante « delta 32 » retenue
Protocole de test équitable :

Mêmes données : la même série journalière pour toutes les méthodes.

Test caché : les 30 derniers jours (1 → 30 novembre 2026). Apprentissage : 21/09/2021 → 31/10/2026 (1 867 jours).

Même horizon : 30 jours, prévision multi-pas. Les arbres et le LSTM sont utilisés de façon récursive (ils réutilisent leurs propres prévisions, jamais les vraies valeurs du test).

Même métrique : MAE (principale), RMSE et MAPE (secondaires).

Aucun réglage sur le test : la configuration de Holt-Winters et la variante du LSTM sont choisies sur une fenêtre de validation (les 30 derniers jours de l’apprentissage).

Reproductibilité : graines aléatoires fixées ; le LSTM est entraîné avec 3 graines (moyenne des prévisions).

📊 Données & Protocole
Source : NESO Data Portal, Day-Ahead Power Exchange prices (Nord Pool), fichier « N2EX GB Day-Ahead Price » (CSV).

Lien : https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool

Licence : NESO Open Data Licence. Données sur 5 ans glissants, mises à jour quotidiennement.

Unité : £/MWh, pour une livraison le lendemain.

Téléchargement : 2 décembre 2026.

Contenu du fichier Nord_Pool.csv : 45 553 observations horaires, du 20/09/2021 au 01/12/2026, sans jour manquant.

Préparation : deux jours incomplets sont retirés (20/09/2021 et 01/12/2026), puis les prix sont agrégés en moyenne journalière : 1 897 jours, du 21/09/2021 au 30/11/2026. Aucune autre donnée n’est supprimée.

⚠️ La fenêtre de 5 ans est glissante : un téléchargement ultérieur ne donnera plus le même début ni la même fin. Conservez la copie de Nord_Pool.csv fournie avec le projet pour reproduire les résultats.

🏆 Résultats
Test principal (1 → 30 novembre 2026), en £/MWh :

Rang	Modèle	Famille	MAE	RMSE
1	LSTM (variante « delta 32 », moyenne de 3 graines)	Deep learning	17,91	25,49
2	Naive	Référence	21,24	25,38
3	Holt-Winters	Statistique	30,56	34,56
4	Seasonal Naive (7 j)	Référence	65,37	84,80
5	Random Forest	Arbres	79,20	93,73
6	XGBoost	Arbres	81,35	100,81
Robustesse (MAE moyenne sur 4 fenêtres consécutives de 30 jours) :
LSTM 24,4 · Naive 24,8 · Holt-Winters 27,3 · Seasonal Naive 39,0 · Random Forest 40,5 · XGBoost 44,9.

Lecture des résultats
Le LSTM a la meilleure MAE sur novembre, mais il est à égalité avec le naïf en moyenne sur 4 fenêtres (2 fenêtres sur 4). Sa RMSE n’est pas meilleure que celle du naïf, et sa prévision est très lisse.

Holt-Winters est le meilleur modèle statistique, solide et explicable.

Les arbres dérivent en novembre : changement de niveau des prix et accumulation d’erreur de la prévision récursive.

Une fuite d’information (donner les vraies valeurs en retard aux arbres) ferait passer le Random Forest de 79,20 à 15,97 de MAE : cette erreur est évitée et démontrée dans le notebook.

📸 Galerie & Analyse Détaillée des Images
Chaque image est accompagnée d’une Explication, d’une Analyse, d’une Description, d’un Résultat et d’une Interprétation.

1. Visualisation de la série journalière
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/visualisation.png

Explication : Trace de la série journalière moyenne N2EX GB sur toute la période, avec moyenne mobile 30 jours, écart-type mobile 30 jours et moyenne globale.

Analyse : On distingue clairement la crise énergétique 2021-2022 (pics > 500 £/MWh), une accalmie 2023-2025 (~80-100 £/MWh), puis une remontée fin 2026.

Description : Graphique multi-courbes mettant en évidence les régimes de prix et la volatilité.

Résultat : Le changement de régime est confirmé visuellement ; l’écart-type mobile explose en 2021-2022.

Interprétation : La série est non stationnaire en niveau avec des changements de régime marqués, ce qui justifie des modèles adaptatifs (Holt-Winters, LSTM) et une analyse de robustesse multi-fenêtres.

2. Décomposition additive classique (période = 7 jours)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/decomposition.png

Explication : Décomposition en 4 composantes : Prix, Trend, Seasonal (7 j), Resid.

Analyse : La tendance reflète les régimes macro-économiques ; la composante saisonnière est régulière ; les résidus sont centrés mais avec quelques outliers.

Description : Graphique en 4 panneaux généré par seasonal_decompose.

Résultat : La saisonnalité hebdomadaire est bien captée ; la tendance domine largement la variance.

Interprétation : Confirme l’intérêt d’une composante saisonnière (7 j) dans Holt-Winters et la nécessité de gérer les ruptures de tendance.

3. Saisonnalité (mois, jour de semaine, année)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/saisonnalite.png

Explication : Boîtes à moustaches des prix par mois, par jour de la semaine (0 = lundi) et par année.

Analyse : Les mois d’hiver (1, 2, 12) et l’année 2022 présentent les niveaux et dispersions les plus élevés. Le jour de la semaine montre peu de différence de médiane mais des extrêmes marqués.

Description : Trois sous-graphiques comparatifs.

Résultat : Saisonnalité annuelle marquée (hiver) et effet année très fort (2022).

Interprétation : La dimension annuelle et le régime 2022 doivent être pris en compte dans l’interprétation ; la saisonnalité hebdomadaire est moins nette en médiane mais visible sur les extrêmes.

4. Périodogramme (cycles de 2 à 15 jours)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/periodogramme.png

Explication : Spectre de puissance des cycles de 2 à 15 jours.

Analyse : Un pic très net apparaît à 7,0 jours, avec une puissance > 55 000.

Description : Graphique de périodogramme avec ligne pointillée marquant le pic.

Résultat : La périodicité dominante est hebdomadaire (7 jours).

Interprétation : Justifie le choix de période = 7 pour la décomposition, le Seasonal Naive (7 j) et la composante saisonnière de Holt-Winters.

5. Autocorrélation et autocorrélation partielle (ACF / PACF)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/autocoloration.png

Explication : ACF et PACF jusqu’à 60 retards.

Analyse : L’ACF décroît lentement (mémoire longue, non-stationnarité). La PACF coupe après le retard 1, avec un pic secondaire vers 7.

Description : Deux panneaux côte à côte.

Résultat : Persistance forte + saisonnalité hebdomadaire résiduelle.

Interprétation : Confirme la non-stationnarité en niveau et la pertinence d’une différenciation (d = 1) pour un ARIMA éventuel, ainsi que l’intérêt des lags dans les arbres et le LSTM.

6. Tests de stationnarité (ADF et KPSS)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/DFE.png

Explication : Sorties des tests ADF et KPSS sur la série brute et sur la série différenciée une fois.

Analyse : Sur la série brute : ADF p ≈ 0,0069 (rejette la racine unitaire) et KPSS p ≈ 0,0100 (rejette la stationnarité) → verdict contradictoire (niveau qui dérive / changement de régime). Sur la série différenciée : ADF p ≈ 0,0000 et KPSS p ≈ 0,1000 → stationnaire (les deux tests concordent).

Description : Capture du notebook montrant les statistiques et les verdicts.

Résultat : La série différenciée une fois est stationnaire.

Interprétation : Cohérent avec les changements de régime ; pour un ARIMA, d = 1 serait approprié. Les modèles utilisés (Holt-Winters, arbres, LSTM) n’exigent pas la stationnarité.

7. Méthodes de référence (Naive et Seasonal Naive 7 j)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/reference.png

Explication : Prévisions Naive (ligne grise plate) et Seasonal Naive 7 j (ligne rouge en dents de scie) comparées au réel (noir).

Analyse : Le Naive reste plat autour de 210 £/MWh et suit grossièrement le niveau ; le Seasonal Naive reproduit les oscillations hebdomadaires mais amplifie les extrêmes.

Description : Graphique Réel vs Prévision sur les 30 jours de test.

Résultat : Naive MAE = 21,24 ; Seasonal Naive MAE = 65,37.

Interprétation : Le Naive est une référence solide car la série est très persistante ; le Seasonal Naive souffre de la forte volatilité hebdomadaire de novembre 2026.

8. Holt-Winters — Réel vs Prévision
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/Holt-Winters.png

Explication : Prévision Holt-Winters (orange) comparée au réel (noir) sur 30 jours.

Analyse : Le modèle capture le niveau moyen (~215-230) mais lisse les creux et pics journaliers.

Description : Graphique Train (60 j) + Réel + Holt-Winters.

Résultat : MAE = 30,56 ; RMSE = 34,56.

Interprétation : Meilleur modèle statistique, robuste et explicable ; pénalisé par le changement de niveau de novembre.

9. Modèles à arbres (Random Forest & XGBoost, prévision récursive)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/RandomForest.png

Explication : Prévisions récursives de Random Forest (vert) et XGBoost (bleu-vert) vs réel (noir).

Analyse : Les deux modèles dérivent vers le haut (300-380 £/MWh) à partir de la mi-novembre, alors que le réel reste autour de 175-230.

Description : Graphique multi-courbes sur les 30 jours de test.

Résultat : RF MAE = 79,20 ; XGBoost MAE = 81,35.

Interprétation : Accumulation d’erreur de la prévision récursive + changement de niveau des prix ; les arbres extrapolent mal hors de leur domaine d’entraînement.

10. Choix de la variante LSTM (validation uniquement)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/LSTM.png

Explication : Comparaison des MAE de validation sur 30 jours pour 4 variantes : delta 32, delta 64-32, niveau 32, niveau 64-32, avec la référence Naive (31,4) en pointillés.

Analyse : delta 32 obtient la meilleure MAE (~31), suivie de delta 64-32 (~31,5) ; les variantes « niveau » sont moins bonnes (~36-38).

Description : Diagramme en barres horizontales.

Résultat : La variante delta 32 est retenue.

Interprétation : La modélisation en différences (delta) est plus adaptée que la modélisation en niveau, ce qui est cohérent avec la non-stationnarité.

11. Évaluation du LSTM (delta 32) — Réel vs Prévision
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/evaluation.png

Explication : Prévision LSTM (moyenne de 3 graines, magenta) vs réel (noir) sur 30 jours.

Analyse : La prévision est très lisse (~195 → 175) et ne capture pas les oscillations journalières ; elle reste néanmoins proche du niveau moyen.

Description : Graphique Train (60 j) + Réel + LSTM.

Résultat : MAE = 17,91 ; RMSE = 25,49.

Interprétation : Meilleure MAE sur novembre, mais prévision lisse et RMSE non meilleure que le Naive ; performance à nuancer par la robustesse.

12. Comparaison globale des modèles
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/Comparaison.png

Explication : Deux panneaux : (gauche) barres horizontales de MAE sur les 30 jours cachés ; (droite) prévisions de tous les modèles vs réel.

Analyse : Classement MAE : LSTM 17,9 < Naive 21,2 < Holt-Winters 30,6 < Seasonal Naive 65,4 < RF 79,2 < XGBoost 81,3. À droite, on voit la dérive des arbres et la platitude du LSTM.

Description : Graphique combiné barres + courbes.

Résultat : Le classement confirme LSTM et Naive en tête ; les arbres sont distancés.

Interprétation : Résumé visuel du test équitable ; met en évidence le compromis biais/variance et la difficulté de la prévision multi-pas.

13. Analyse des résidus — LSTM (moyenne 3 graines)
https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/Analyse_r%C3%A9sidus.png

Explication : Quatre panneaux : résidus dans le temps, distribution des résidus (moyenne = -15,4), résidus vs prévisions, ACF des résidus.

Analyse : Les résidus montrent une structure temporelle (pas de bruit blanc) et une moyenne négative (-15,4), signe d’un biais systématique. L’ACF des résidus présente des autocorrélations significatives.

Description : Diagnostic complet des résidus du LSTM.

Résultat : Résidus non indépendants et biaisés ; le modèle n’a pas capté toute la dynamique.

Interprétation : La prévision lisse du LSTM laisse des résidus corrélés ; des variables exogènes (météo, gaz, demande) ou un modèle hybride pourraient améliorer la capture de la dynamique.

⚠️ Limites
Une seule fenêtre principale de 30 jours, tombant sur un mois de changement de niveau.

Série univariée, agrégée en moyenne journalière, sans variables explicatives (gaz, vent, demande, météo).

Changement de régime : la crise de 2021-2022 est très différente du reste de la période.

LSTM sensible à l’initialisation ; validation de seulement 30 jours pour choisir sa variante, qui recoupe l’une des fenêtres de robustesse.

🚀 Exécution
Google Colab (recommandé) : importer le notebook et Nord_Pool.csv dans le même dossier, puis Exécution → Tout exécuter.
Durée indicative : 30 à 45 minutes (le LSTM domine, notamment dans l’analyse de robustesse ; mettre ROLLING_LSTM = False pour la raccourcir).

```En local (Python 3.10 ou plus) :
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn tensorflow
pip install xgboost   # optionnel : sans lui, seul le Random Forest représente les arbres
jupyter notebook Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb
Le notebook cherche Nord_Pool.csv dans le dossier courant.
```

📚 Références
NESO Data Portal, Day-Ahead Power Exchange prices (Nord Pool), données publiées conformément au règlement (UE) n° 543/2013.

Cours Séries temporelles, Dr. Ameny Rjiba, M2 BDDS, Horizon University (séances 1 à 6).

👨‍💻 Auteurs
KAYUMBA KABESE Martin · KABANGE MBUYA Sylvain
Master 2 Big Data & Data Science — Horizon University
Projet de contrôle continu — Analyse de Séries Temporelles — 2026/2027

Développé avec passion pour la science des données et la prévision des séries temporelles. ⚡

