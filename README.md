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
