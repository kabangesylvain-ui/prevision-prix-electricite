# Prévision du prix de l’électricité sur le marché de gros britannique (N2EX GB)

Projet de contrôle continu · **Analyse de Séries Temporelles** · Master 2 Big Data & Data Science · Horizon University  
Enseignante : Dr. Ameny Rjiba · Présentation : 20 janvier 2027

**Auteurs :** KAYUMBA KABESE Martin · KABANGE MBUYA Sylvain

---

## 1. Objectif

Prévoir le **prix de gros de l’électricité du marché day-ahead (marché du lendemain) N2EX GB** sur un horizon de **30 jours**, avec trois familles de méthodes, puis les comparer par la **MAE** selon un test équitable :

| Famille | Méthodes |
|---|---|
| Références (points de départ à battre) | Naive, Seasonal Naive (7 jours) |
| Statistique | Holt-Winters |
| Arbres | Random Forest, XGBoost |
| Deep learning | LSTM |

## 2. Données

- **Source :** NESO Data Portal, *Day-Ahead Power Exchange prices (Nord Pool)*, fichier « N2EX GB Day-Ahead Price » (CSV).
- **Lien :** https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool
- **Licence :** NESO Open Data Licence. Données sur 5 ans glissants, mises à jour quotidiennement.
- **Unité :** £/MWh, pour une livraison le lendemain.
- **Téléchargement :** 2 décembre 2026.
- **Contenu du fichier `Nord_Pool.csv` :** 45 553 observations horaires, du 20/09/2021 au 01/12/2026, sans jour manquant.

**Préparation :** deux jours incomplets sont retirés (20/09/2021 et 01/12/2026), puis les prix sont agrégés en **moyenne journalière** : **1 897 jours**, du 21/09/2021 au 30/11/2026. Aucune autre donnée n’est supprimée.

> ⚠️ La fenêtre de 5 ans est glissante : un téléchargement ultérieur ne donnera plus le même début ni la même fin. **Conservez la copie de `Nord_Pool.csv`** fournie avec le projet pour reproduire les résultats.

## 3. Contenu du dépôt

| Fichier | Description |
|---|---|
| `Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb` | Notebook complet, avec ses sorties |
| `Nord_Pool.csv` | Données brutes (copie du 2 décembre 2026) |
| `Presentation_Prevision_prix_electricite_N2EX_GB.pptx` | Présentation orale (10 minutes) |
| `README.md` | Ce fichier |

## 4. Structure du notebook

0. Chargement et nettoyage
1. Analyse exploratoire (statistiques, outliers, décomposition, périodogramme, ACF/PACF, tests ADF et KPSS)
2. Protocole du test équitable
3. Méthodes de référence
4. Holt-Winters
5. Random Forest et XGBoost (prévision récursive)
6. LSTM (diagnostic et choix de la variante sur validation)
7. Comparaison, analyse des résidus, robustesse sur 4 fenêtres, sensibilité au régime de prix
8. Conclusion (générée à partir des résultats)

## 5. Protocole (test équitable)

- **Mêmes données :** la même série journalière pour toutes les méthodes.
- **Test caché :** les 30 derniers jours (1 → 30 novembre 2026). Apprentissage : 21/09/2021 → 31/10/2026 (1 867 jours).
- **Même horizon :** 30 jours, prévision multi-pas. Les arbres et le LSTM sont utilisés de façon **récursive** (ils réutilisent leurs propres prévisions, jamais les vraies valeurs du test).
- **Même métrique :** MAE (principale), RMSE et MAPE (secondaires).
- **Aucun réglage sur le test :** la configuration de Holt-Winters et la variante du LSTM sont choisies sur une **fenêtre de validation** (les 30 derniers jours de l’apprentissage).
- **Reproductibilité :** graines aléatoires fixées ; le LSTM est entraîné avec 3 graines (moyenne des prévisions).

## 6. Résultats

**Test principal** (1 → 30 novembre 2026), en £/MWh :

| Rang | Modèle | Famille | MAE | RMSE |
|:---:|---|---|:---:|:---:|
| 1 | LSTM (variante « delta 32 », moyenne de 3 graines) | Deep learning | **17,91** | 25,49 |
| 2 | Naive | Référence | 21,24 | 25,38 |
| 3 | Holt-Winters | Statistique | 30,56 | 34,56 |
| 4 | Seasonal Naive (7 j) | Référence | 65,37 | 84,80 |
| 5 | Random Forest | Arbres | 79,20 | 93,73 |
| 6 | XGBoost | Arbres | 81,35 | 100,81 |

**Robustesse** (MAE moyenne sur 4 fenêtres consécutives de 30 jours) : LSTM 24,4 · Naive 24,8 · Holt-Winters 27,3 · Seasonal Naive 39,0 · Random Forest 40,5 · XGBoost 44,9.

### Lecture des résultats

- Le **LSTM** a la meilleure MAE sur novembre, mais il est **à égalité avec le naïf** en moyenne sur 4 fenêtres (2 fenêtres sur 4). Sa RMSE n’est pas meilleure que celle du naïf, et sa prévision est très lisse.
- **Holt-Winters** est le meilleur modèle statistique, solide et explicable.
- Les **arbres** dérivent en novembre : changement de niveau des prix et accumulation d’erreur de la prévision récursive.
- Une **fuite d’information** (donner les vraies valeurs en retard aux arbres) ferait passer le Random Forest de 79,20 à 15,97 de MAE : cette erreur est évitée et démontrée dans le notebook.

## 7. Limites

- Une seule fenêtre principale de 30 jours, tombant sur un mois de changement de niveau.
- Série univariée, agrégée en moyenne journalière, sans variables explicatives (gaz, vent, demande, météo).
- Changement de régime : la crise de 2021-2022 est très différente du reste de la période.
- LSTM sensible à l’initialisation ; validation de seulement 30 jours pour choisir sa variante, qui recoupe l’une des fenêtres de robustesse.

## 8. Exécution

**Google Colab (recommandé) :** importer le notebook et `Nord_Pool.csv` dans le même dossier, puis *Exécution → Tout exécuter*.  
Durée indicative : 30 à 45 minutes (le LSTM domine, notamment dans l’analyse de robustesse ; mettre `ROLLING_LSTM = False` pour la raccourcir).

**En local (Python 3.10 ou plus) :**

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn tensorflow
pip install xgboost   # optionnel : sans lui, seul le Random Forest représente les arbres
jupyter notebook Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb
```

Le notebook cherche `Nord_Pool.csv` dans le dossier courant.

## 9. Références

- NESO Data Portal, *Day-Ahead Power Exchange prices (Nord Pool)*, données publiées conformément au règlement (UE) n° 543/2013.
- Cours *Séries temporelles*, Dr. Ameny Rjiba, M2 BDDS, Horizon University (séances 1 à 6).
