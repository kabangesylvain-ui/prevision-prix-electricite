<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:141e30,100:243b55&height=200&section=header&text=Prix%20de%20l%27%C3%A9lectricit%C3%A9%20N2EX%20GB&fontSize=40&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Pr%C3%A9vision%20de%20s%C3%A9ries%20temporelles%20%C2%B7%20Naive%20%C2%B7%20Holt-Winters%20%C2%B7%20Arbres%20%C2%B7%20LSTM&descSize=18&descAlignY=60" alt="Bannière Prévision du prix de l'électricité" width="100%">

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=20&pause=1200&color=F7B733&center=true&vCenter=true&width=820&lines=1+897+jours+de+prix+%C2%B7+sept.+2021+%E2%86%92+nov.+2026;6+m%C3%A9thodes+compar%C3%A9es+sur+30+jours+cach%C3%A9s;Test+%C3%A9quitable+%C2%B7+aucune+fuite+d'information;Un+mod%C3%A8le+simple+est-il+battu+par+un+LSTM+%3F" alt="Texte animé">

<br> 

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-3B7EA1)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&logoColor=white)

**Contrôle continu · Analyse de séries temporelles · Master 2 Big Data & Data Science · Horizon University**

*Enseignante : Dr. Ameny Rjiba · Présentation : 20 janvier 2027*
*Auteurs : Martin Kayumba Kabese · Sylvain Kabange Mbuya*

<img src="image/Comparaison.png" alt="Comparaison des modèles : erreur moyenne et prévisions" width="92%">

</div>

---

> **En 30 secondes.** Six méthodes prévoient le **prix journalier moyen du marché de gros britannique (N2EX GB, day-ahead)** sur **30 jours cachés** (novembre 2026), avec un protocole identique pour toutes. Le **LSTM** obtient la meilleure erreur absolue moyenne (**17,91 £/MWh**), devant le **modèle naïf** (21,24) et Holt-Winters (30,56). Mais cette victoire est **fragile** : elle disparaît sur les 4 fenêtres de robustesse (24,4 contre 24,8), et le naïf a une meilleure RMSE. Les **arbres** (79 et 81) dérivent loin du réel. La leçon du projet : **sur cette série très persistante, un modèle simple est très difficile à battre**.

### 🏅 Résultats clés (test : 1ᵉʳ → 30 novembre 2026, en £/MWh)

| Rang | Modèle | Famille | MAE | RMSE |
|:---:|--------|---------|:---:|:----:|
| 🥇 | **LSTM** (variante « delta 32 », moyenne de 3 graines) | Deep learning | **17,91** | 25,49 |
| 🥈 | Naive | Référence | 21,24 | **25,38** |
| 🥉 | Holt-Winters | Statistique | 30,56 | 34,56 |
| 4 | Seasonal Naive (7 j) | Référence | 65,37 | 84,80 |
| 5 | Random Forest | Arbres | 79,20 | 93,73 |
| 6 | XGBoost | Arbres | 81,35 | 100,81 |

---

## 📑 Table des matières

| | Section | | Section |
|---|---------|---|---------|
| 1 | [Contexte et objectif](#-contexte-et-objectif) | 9 | [Résultats détaillés](#-résultats-détaillés) |
| 2 | [Le problème central](#-le-problème-central) | 10 | [Ce que les graphiques démontrent](#-ce-que-les-graphiques-démontrent) |
| 3 | [Description du projet](#-description-du-projet) | 11 | [Contrôle de cohérence](#-contrôle-de-cohérence) |
| 4 | [Données](#-données) | 12 | [Analyse critique](#-analyse-critique) |
| 5 | [Protocole équitable](#-protocole-équitable) | 13 | [Exécution](#-exécution) |
| 6 | [Méthodes comparées](#-méthodes-comparées) | 14 | [Structure du dépôt](#-structure-du-dépôt) |
| 7 | [Démonstration commentée](#-démonstration-commentée) | 15 | [Compétences démontrées](#-compétences-démontrées) |
| 8 | [Lecture des résultats](#-lecture-des-résultats) | 16 | [Limites et perspectives](#-limites-et-perspectives) |

---

## 🎯 Contexte et objectif

Le prix de l'électricité sur le **marché day-ahead** (marché du lendemain) est fixé chaque jour pour la livraison du jour suivant. Le prévoir sert à acheter ou vendre au bon moment, à planifier une consommation industrielle ou à gérer un risque. Mais cette série est **volatile** et a connu une **crise d'ampleur en 2021-2022**, ce qui rend les modèles faciles à tromper.

**Objectif :** prévoir ce prix sur **30 jours** avec trois familles de méthodes, puis les comparer **équitablement** par la MAE.

| Famille | Méthodes |
|---------|----------|
| **Références** (points de départ à battre) | Naive, Seasonal Naive (7 jours) |
| **Statistique** | Holt-Winters |
| **Arbres** | Random Forest, XGBoost |
| **Deep learning** | LSTM |

## 🧩 Le problème central

> **Un modèle sophistiqué (arbres, réseau de neurones) bat-il réellement un modèle trivial sur une série d'électricité, quand on le compare avec un protocole sans triche, sur un horizon de 30 jours ?**

| Difficulté | Pourquoi c'est difficile | Réponse apportée |
|------------|--------------------------|------------------|
| **Série instable** | Niveau et variabilité changent fortement (crise de 2022) | Analyse exploratoire, tests de stationnarité, comparaison à des références |
| **Comparaison équitable** | Chaque modèle peut être avantagé par son réglage | Mêmes données, même test caché, même horizon, même métrique |
| **Fuite d'information** | Donner les vraies valeurs passées aux arbres fausse tout | Prévision **récursive** (le modèle réutilise ses propres prévisions) |
| **Réglage sur le test** | On finit par choisir ce qui marche sur le test | Choix des modèles sur une **fenêtre de validation** séparée |
| **Hasard de l'initialisation** | Un LSTM varie d'une graine à l'autre | 3 graines, moyenne des prévisions |
| **Une seule fenêtre** | Un bon score sur un mois peut être de la chance | 4 fenêtres de 30 jours pour la robustesse |

## 📖 Description du projet

Le projet couvre toute la chaîne d'analyse :

1. **Nettoyage** d'un fichier horaire de 45 553 observations, puis **agrégation journalière** (1 897 jours).
2. **Analyse exploratoire** : statistiques, valeurs extrêmes, décomposition, périodogramme, ACF/PACF, tests ADF et KPSS.
3. **Modélisation** avec 6 méthodes.
4. **Évaluation** par MAE (métrique principale), RMSE et MAPE.
5. **Analyse des résidus**, **robustesse** sur 4 fenêtres et **sensibilité au régime de prix**.

## 🗂️ Données

| Élément | Détail |
|---------|--------|
| **Source** | NESO Data Portal, *Day-Ahead Power Exchange prices (Nord Pool)*, fichier « N2EX GB Day-Ahead Price » |
| **Lien** | https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool |
| **Licence** | NESO Open Data Licence (attribution à conserver) |
| **Unité** | £/MWh, livraison le lendemain |
| **Téléchargement** | 2 décembre 2026 |
| **Fichier brut** | `Nord_Pool.csv` : 45 553 observations horaires, du 20/09/2021 au 01/12/2026 |
| **Préparation** | Retrait de 2 jours incomplets (20/09/2021 et 01/12/2026), puis moyenne journalière : **1 897 jours** (21/09/2021 → 30/11/2026) |

> ⚠️ La fenêtre de 5 ans est **glissante** : un téléchargement ultérieur ne donnera ni le même début ni la même fin. **Conservez la copie de `Nord_Pool.csv`** du dépôt pour reproduire les résultats.

## ⚖️ Protocole équitable

```mermaid
gantt
    title Découpage temporel
    dateFormat YYYY-MM-DD
    axisFormat %b %Y
    section Données
    Apprentissage (1 867 jours)            :done, 2021-09-21, 2026-10-31
    Validation (30 j, choix des modèles)   :active, 2026-10-02, 2026-10-31
    Test caché (30 jours)                  :crit, 2026-11-01, 2026-11-30
```

| Règle | Application |
|-------|-------------|
| **Mêmes données** | La même série journalière pour toutes les méthodes |
| **Test caché** | Les 30 derniers jours (1ᵉʳ → 30 nov. 2026) ; apprentissage 21/09/2021 → 31/10/2026 |
| **Même horizon** | 30 jours, prévision multi-pas ; arbres et LSTM utilisés de façon **récursive** |
| **Même métrique** | MAE (principale), RMSE et MAPE (secondaires) |
| **Aucun réglage sur le test** | Configuration de Holt-Winters et variante du LSTM choisies sur la **validation** (30 derniers jours de l'apprentissage) |
| **Reproductibilité** | Graines fixées ; LSTM entraîné avec 3 graines (moyenne des prévisions) |

## 🧪 Méthodes comparées

| Méthode | Principe | Rôle dans l'étude |
|---------|----------|-------------------|
| **Naive** | Répète la dernière valeur connue | Référence à battre |
| **Seasonal Naive (7 j)** | Répète la dernière semaine | Référence saisonnière |
| **Holt-Winters** | Lissage exponentiel (niveau, tendance, saisonnalité) | Modèle statistique, explicable |
| **Random Forest** | Arbres de décision sur retards, en mode récursif | Apprentissage automatique |
| **XGBoost** | Arbres boostés, en mode récursif | Apprentissage automatique |
| **LSTM** | Réseau récurrent, variante choisie sur validation | Deep learning |

## 📸 Démonstration commentée

Les graphiques suivent la démarche du notebook : **comprendre la série → poser des références → tester les modèles → comparer → diagnostiquer**. Chacun est expliqué : ce qu'on **observe**, ce que ça **démontre**, et ce qu'il **reste à corriger**.

### Étape 1 · Comprendre la série

#### 1.1 · Le prix journalier et ses régimes

<p align="center">
  <img src="image/visualisation.png" alt="Prix journalier moyen N2EX GB" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Le prix journalier (bleu), sa **moyenne mobile sur 30 jours** (orange), son **écart-type mobile** (rouge pointillé) et la **moyenne globale** (gris pointillé, environ 118 £/MWh). Pics vers **575 £/MWh** (été 2022), **570** (décembre 2022) et **410** (fin 2021). Entre 2023 et mi-2026, le prix reste autour de **50 à 130**. Fin 2026, la moyenne mobile remonte vers **200 à 250**. |
| 🧠 **Interprétation** | La série n'est **pas stable** : son niveau et sa variabilité changent de régime (écart-type mobile d'environ 100 en 2022, 10 à 30 en 2024-2025, environ 55 fin 2026). La moyenne globale ne représente **aucun régime réel**. Surtout, **le mois de test (novembre 2026) tombe en pleine remontée des prix**, ce qui en fait un test difficile et peu représentatif. |
| ⚠️ **À corriger** | L'axe horizontal s'étend jusqu'en 2027 alors que les données s'arrêtent en novembre 2026 (zone vide). |
| 🎓 **Compétence** | Lecture de régimes, volatilité mobile |

#### 1.2 · Effets de saison

<p align="center">
  <img src="image/saisonnalite.png" alt="Prix par mois, jour de semaine et année" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Trois boîtes à moustaches : **par mois**, **par jour de semaine** (0 = lundi) et **par année**. Les médianes mensuelles sont proches (environ 90 à 110), avec des valeurs extrêmes jusqu'à environ 570 en août et décembre. Les week-ends (5 et 6) sont **légèrement plus bas** que la semaine. Par année, la médiane passe d'environ **185 (2021)** et **190 (2022, très dispersée)** à environ **95 (2023)**, **70 (2024)**, **80 (2025)** et **110 (2026)**. |
| 🧠 **Interprétation** | L'**effet de l'année domine tout** (un facteur 2 à 3 entre 2022 et 2024), loin devant l'effet du mois ou du jour. Seul le **cycle hebdomadaire** est exploitable, et il est faible. Une saisonnalité annuelle serait ici trompeuse : elle est brouillée par la crise de 2022. |
| ⚠️ **À corriger** | Étiquettes mélangées (« Price », « mois », « jour_semaine ») ; remplacer 0 à 6 par lundi à dimanche. |

#### 1.3 · Décomposition

<p align="center">
  <img src="image/decomposition.png" alt="Décomposition additive classique, période 7 jours" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Décomposition **additive classique**, période de **7 jours** : série, **tendance**, **saisonnalité** et **résidu**. La tendance culmine à environ **510** en 2022, redescend à **50 à 150** de 2023 à 2026, puis remonte vers **220**. La composante saisonnière oscille entre environ **−15 et +7**. Le résidu est large en 2021-2022 (jusqu'à environ ±100, un pic à 180 fin 2022), faible en 2023-2025 (environ ±25), puis s'élargit à nouveau fin 2026 (de −85 à +60). |
| 🧠 **Interprétation** | Le **cycle hebdomadaire est réel mais petit** (une amplitude d'environ 20 £ pour un niveau de 100 à 200) : il explique peu de la variation. La **tendance porte presque toute l'information**. La variance du résidu change avec le niveau : le modèle additif est **mal adapté** (un modèle multiplicatif ou un passage au logarithme serait plus approprié). |
| ⚠️ **À corriger** | La composante saisonnière, tracée sur 5 ans, est **illisible** (un bloc plein) : zoomer sur 8 semaines. Les titres sont en anglais (« Price », « Trend », « Resid »). |

#### 1.4 · Cycle dominant : le périodogramme

<p align="center">
  <img src="image/periodogramme.png" alt="Périodogramme" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Le périodogramme (cycles de 2 à 15 jours) montre un **pic net à 7,0 jours** (force d'environ 58 000), un pic secondaire à **3,5 jours** (environ 16 000) et de petits pics vers 12 jours. |
| 🧠 **Interprétation** | Le **cycle de 7 jours** confirme la période choisie pour la décomposition et pour Holt-Winters. Le pic à 3,5 jours est la **première harmonique** du cycle hebdomadaire (7 ÷ 2) : il n'apporte pas d'information nouvelle. |

#### 1.5 · Mémoire de la série : ACF et PACF

<p align="center">
  <img src="https://raw.githubusercontent.com/kabangesylvain-ui/prevision-prix-electricite/main/image/autocoleration.png" alt="Autocorrélation et autocorrélation partielle" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | L'**ACF** démarre à environ **0,92** et décroît très lentement jusqu'à environ **0,40 à 60 jours**. La **PACF** a un pic dominant au décalage 1 (environ 0,92), puis de petits pics (autour des décalages 3 et 7). |
| 🧠 **Interprétation** | Une ACF qui décroît lentement et une PACF dominée par le premier décalage décrivent une série **très persistante**, proche d'une **marche aléatoire** : demain ressemble beaucoup à aujourd'hui. C'est le signal le plus important de l'exploration : il **annonce que le modèle naïf sera très difficile à battre**, ce que confirment les résultats. |
| ⚠️ **À corriger** | Le fichier s'appelle `autocoloration.png` : renommer en `autocorrelation.png`. |

#### 1.6 · Tests de stationnarité (ADF et KPSS)

| Série | ADF (stat · p-value) | KPSS (stat · p-value) | Verdict |
|-------|:--------------------:|:---------------------:|---------|
| **Brute** | −3,544 · 0,0069 | 2,462 · ≈ 0,0100 | **Contradictoire** : l'ADF rejette la racine unitaire, le KPSS rejette la stationnarité |
| **Différenciée (1 fois)** | −11,988 · 0,0000 | 0,091 · ≈ 0,1000 | **Stationnaire** : les deux tests concordent |

| | |
|---|---|
| 🧠 **Interprétation** | Le verdict contradictoire est le signe classique d'un **niveau qui change de régime** (pas une racine unitaire pure, pas une stationnarité). Une seule différenciation suffit à stabiliser la série. Les p-values du KPSS sont **bornées entre 0,01 et 0,10** : « 0,0100 » signifie « 0,01 ou moins ». Ces tests ne conditionnent pas Holt-Winters, les arbres ni le LSTM ; ils servaient à choisir le paramètre `d` d'un ARIMA, **qui n'est pas testé dans ce projet** (voir les perspectives). |
| ⚠️ **À corriger** | Cette partie est une **capture de code et de sortie** (`DFE.png`), pas un graphique : la présenter en tableau (comme ci-dessus). Le nom `DFE` est peu clair : `adf_kpss.png`. |

### Étape 2 · Les références à battre

<p align="center">
  <img src="image/reference.png" alt="Méthodes de référence : Naive et Seasonal Naive" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Sur le mois de test, le **Naive** est une **ligne horizontale** à environ 212 £/MWh (la dernière valeur connue). Le **Seasonal Naive** reproduit en boucle la **dernière semaine** d'apprentissage, avec des **creux répétés à environ 30 £/MWh**. Le réel (noir) oscille entre environ 170 et 255. |
| 🧠 **Interprétation** | Le naïf, malgré sa simplicité, **suit le niveau moyen** : MAE de 21,24. Le saisonnier est **trois fois moins bon** (65,37) : il copie une semaine d'octobre qui contenait un **creux exceptionnel** (environ 30 £/MWh), et le répète 4 fois. Cela confirme que **le cycle hebdomadaire est trop faible pour être copié tel quel**. |
| 🎓 **Compétence** | Choix de références, lecture critique d'un score |

### Étape 3 · Holt-Winters

<p align="center">
  <img src="image/Holt-Winters.png" alt="Holt-Winters : réel contre prévision" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | La prévision Holt-Winters (orange) reste **entre 205 et 240 £/MWh**, un peu au-dessus de sa valeur de départ, alors que le réel (noir) **redescend vers 175 à 190** après le 10 novembre. |
| 🧠 **Interprétation** | Le modèle **prolonge le niveau récent** (et une légère hausse), mais ne peut pas prévoir le **retournement** : l'erreur reste surtout du **même signe** (surestimation) dans la seconde moitié du mois. MAE de **30,56**, soit **44 % de plus que le naïf**. C'est le meilleur modèle **statistique testé**, mais c'est aussi le seul : aucun ARIMA ni SARIMA n'est comparé. |

### Étape 4 · Les arbres (Random Forest et XGBoost)

<p align="center">
  <img src="image/RandomForest.png" alt="Random Forest et XGBoost : prévision récursive" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Les deux modèles suivent bien la **première semaine**, puis **divergent vers le haut** : le Random Forest monte vers environ **330**, XGBoost vers environ **390**, alors que le réel reste **entre 170 et 255**. |
| 🧠 **Interprétation** | C'est la signature d'une **prévision récursive qui accumule l'erreur** : chaque prévision légèrement trop haute réalimente le modèle, qui s'emballe. S'y ajoute le **changement de niveau** de la série (les prix remontaient en octobre). MAE de **79,20** et **81,35**, soit environ **4 fois** celle du naïf. Le notebook montre qu'une **fuite d'information** (donner les vraies valeurs passées) ferait passer le Random Forest de **79,20 à 15,97** : l'écart mesure l'importance de ce protocole. |
| ⚠️ **À corriger** | L'effet de la fuite d'information n'est visible dans aucun graphique : en ajouter un (deux barres) dans le README. |
| 🎓 **Compétence** | Prévision récursive, détection d'un biais de protocole |

### Étape 5 · Le LSTM

#### 5.1 · Choix de la variante (validation uniquement)

<p align="center">
  <img src="image/LSTM.png" alt="Choix de la variante du LSTM" width="85%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Quatre variantes comparées sur la **MAE de validation** (30 jours) : **delta 32** (environ 30,4), **delta 64-32** (environ 31,3), **niveau 32** (environ 37) et **niveau 64-32** (environ 38). La ligne pointillée donne le **naïf** à **31,4**. |
| 🧠 **Interprétation** | La logique est correcte : la variante est choisie sur la validation, jamais sur le test. Mais l'écart est **faible** : la meilleure variante ne bat le naïf que d'environ **1 point (3 %)**, la deuxième est au même niveau, et les deux variantes « niveau » sont **nettement moins bonnes**. L'avantage futur du LSTM était donc **déjà modeste** avant le test. |

#### 5.2 · Prévision de la variante retenue

<p align="center">
  <img src="image/evaluation.png" alt="LSTM delta 32 : réel contre prévision" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | La prévision du LSTM (violet, moyenne de 3 graines) est une **courbe très lisse** qui descend doucement de **environ 197 à 176 £/MWh**, alors que le réel oscille entre **170 et 255**. |
| 🧠 **Interprétation** | Le LSTM **n'anticipe aucune variation** : il prédit une trajectoire moyenne. Il gagne en MAE (17,91) parce que le réel **retombe vers 175** en fin de mois, précisément là où sa courbe termine. **Ce résultat dépend donc du mois choisi** : sur un mois de hausse, une courbe qui descend perdrait. |
| 🎓 **Compétence** | Réseau récurrent, moyenne de graines, lecture critique d'une prévision lisse |

### Étape 6 · Comparaison finale

<p align="center">
  <img src="image/Comparaison.png" alt="Comparaison des modèles" width="92%">
</p>

| | |
|---|---|
| 👁️ **Observation** | **À gauche**, l'erreur moyenne sur les 30 jours cachés (plus petit = meilleur) : LSTM 17,9 · Naive 21,2 · Holt-Winters 30,6 · Seasonal Naive 65,4 · Random Forest 79,2 · XGBoost 81,3. **À droite**, toutes les prévisions : les arbres montent jusqu'à environ 390 et le saisonnier plonge à environ 30. |
| 🧠 **Interprétation** | Deux groupes se dégagent : **LSTM, Naive et Holt-Winters** restent près du réel ; **Seasonal Naive et les arbres** s'en éloignent fortement. Le classement, en gras dans la présentation, ne dit pas tout : le LSTM l'emporte de **3,3 £/MWh (−15,7 %)**, un écart **non testé statistiquement** sur 30 jours. |
| ⚠️ **À corriger** | L'étiquette du XGBoost affiche 81,3 alors que la valeur est 81,35 (arrondi inférieur). Ajouter un intervalle d'incertitude ou un test de comparaison (Diebold-Mariano). |

### Étape 7 · Diagnostic des résidus du LSTM

<p align="center">
  <img src="image/Analyse_r%C3%A9sidus.png" alt="Analyse des résidus du LSTM" width="95%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Quatre panneaux : **résidus dans le temps** (le plus souvent positifs, avec des pics d'environ **+70** vers le 9-10 novembre et **+58** vers le 27), **histogramme** (moyenne = **15,4**), **résidus contre prévisions** (nuage de −10 à +70 pour des prévisions de 177 à 198) et **ACF des résidus** (valeur d'environ **0,38 au décalage 1**, le reste dans la bande). |
| 🧠 **Interprétation** | Le **biais est de +15,4 £/MWh** : le modèle **sous-estime en moyenne**. Comme la MAE est de 17,91, **plus de 85 % de l'erreur est systématique** (un décalage constant), pas aléatoire. En déduisant l'écart-type à partir de la RMSE (25,49² − 15,4²), on trouve environ **20,3**. Une corrélation résiduelle d'environ 0,38 au décalage 1 indique que **de l'information reste inexploitée** : les erreurs d'un jour annoncent celles du lendemain. |
| 💡 **Piste** | Corriger le biais (centrer la prévision) ou ajouter un terme correctif ferait probablement baisser la MAE : une piste à tester sur la validation, pas sur le test. |
| 🎓 **Compétence** | Diagnostic de résidus (biais, dispersion, autocorrélation) |

## 📊 Résultats détaillés

### Test principal et robustesse

| Modèle | MAE (test, nov. 2026) | RMSE (test) | MAE moyenne sur 4 fenêtres |
|--------|:---------------------:|:-----------:|:--------------------------:|
| **LSTM** | **17,91** | 25,49 | **24,4** |
| **Naive** | 21,24 | **25,38** | 24,8 |
| Holt-Winters | 30,56 | 34,56 | 27,3 |
| Seasonal Naive (7 j) | 65,37 | 84,80 | 39,0 |
| Random Forest | 79,20 | 93,73 | 40,5 |
| XGBoost | 81,35 | 100,81 | 44,9 |

## 🔎 Lecture des résultats

| Constat | Détail |
|---------|--------|
| **Le LSTM gagne en MAE, pas partout** | Il a la meilleure MAE sur novembre mais une **RMSE légèrement moins bonne que le naïf** (25,49 contre 25,38) |
| **Avantage non robuste** | Sur 4 fenêtres : 24,4 contre 24,8, soit **1,6 % d'écart, à égalité en pratique** (2 fenêtres sur 4) |
| **Holt-Winters solide** | Le meilleur modèle statistique testé, explicable, mais 44 % moins bon que le naïf sur novembre |
| **Les arbres dérivent** | Changement de niveau et accumulation d'erreur de la prévision récursive |
| **La fuite d'information est démontrée** | Random Forest : 79,20 avec protocole correct, 15,97 si l'on donne les vraies valeurs passées |
| **Un modèle simple est dur à battre** | Cohérent avec l'ACF (≈ 0,92 au décalage 1) : la série est très persistante |

## ✅ Ce que les graphiques démontrent

| Capacité | Illustrée par |
|----------|---------------|
| Exploration complète d'une série réelle | Étape 1 (6 analyses) |
| Détection des régimes de prix et de la volatilité | Étape 1.1 |
| Test de stationnarité et lecture d'un verdict contradictoire | Étape 1.6 |
| Références solides pour juger les modèles | Étape 2 |
| Comparaison de trois familles de méthodes | Étapes 3 à 6 |
| Prévision récursive sans fuite d'information | Étape 4 |
| Sélection de modèle sur validation, jamais sur le test | Étape 5.1 |
| Diagnostic de biais et d'autocorrélation des erreurs | Étape 7 |
| Esprit critique : un score n'est pas une preuve | Lecture des résultats |

## 🧪 Contrôle de cohérence

Les chiffres des différentes sources se recoupent. Ces vérifications sont calculées à partir des valeurs publiées ou visibles sur les graphiques.

| Contrôle | Calcul | Résultat |
|----------|--------|----------|
| Nombre de jours | 20/09/2021 → 01/12/2026 = 1 899 jours, moins 2 jours incomplets | **1 897** ✅ |
| Heures | 1 897 × 24 = 45 528, contre 45 553 observations | 25 h dans les 2 jours retirés ✅ |
| Apprentissage | 1 897 − 30 jours de test | **1 867** ✅ |
| RMSE ≥ MAE pour chaque modèle | 25,38 ≥ 21,24 · 25,49 ≥ 17,91 · 34,56 ≥ 30,56 · 84,80 ≥ 65,37 · 93,73 ≥ 79,20 · 100,81 ≥ 81,35 | ✅ |
| MAE ≥ \|biais\| du LSTM | 17,91 ≥ 15,4 | ✅ |
| Écart-type implicite des résidus du LSTM | √(25,49² − 15,4²) | ≈ **20,3** (plausible avec l'histogramme) ✅ |
| Gain du LSTM sur le naïf | (21,24 − 17,91) / 21,24 | **−15,7 %** ✅ |
| Étiquettes du graphique de comparaison | 17,9 · 21,2 · 30,6 · 65,4 · 79,2 · 81,3 | Concordent avec le tableau (81,35 arrondi à 81,3) ✅ |
| Période du périodogramme | pic à 7,0 jours | Concorde avec la période de décomposition ✅ |
| Classement en robustesse | LSTM < Naive < Holt-Winters < Seasonal Naive < RF < XGBoost | Même ordre que sur le test, sauf RF/Seasonal Naive ⚠️ |
| Fenêtres hors novembre (déduit de la moyenne sur 4) | LSTM ≈ (4 × 24,4 − 17,91) / 3 ≈ **26,6** ; Naive ≈ **26,0** | Le LSTM ne bat plus le naïf hors novembre ⚠️ *(si novembre est l'une des 4 fenêtres : à confirmer)* |
| Fuite d'information (79,20 → 15,97) | Chiffre du notebook | Non visible sur les graphiques ⚠️ |
| Classement par RMSE | Naive (25,38) devant LSTM (25,49) | Le « premier » change selon la métrique ⚠️ |

## 🔬 Analyse critique

Un projet de prévision ne se juge pas seulement à son meilleur score. Voici les points de vigilance observés, leur cause probable et le correctif prévu.

| Constat | Où | Cause probable | Correctif prévu |
|---------|-----|----------------|-----------------|
| **Victoire du LSTM fragile** : à égalité avec le naïf sur 4 fenêtres, RMSE moins bonne | Résultats | Un seul mois de test, en phase de retournement | Présenter le résultat comme « équivalent au naïf » et ajouter un test de Diebold-Mariano |
| **Prévision LSTM très lisse** (descente régulière) | Étape 5.2 | Le réseau prédit une trajectoire moyenne | Comparer avec une prévision probabiliste (intervalles) |
| **Biais de +15,4 £/MWh** : 85 % de la MAE | Étape 7 | Sous-estimation systématique | Correction de biais choisie sur la validation |
| **Résidus autocorrélés (≈ 0,38 au décalage 1)** | Étape 7 | Information restante non modélisée | Ajouter un terme autorégressif ou un modèle hybride |
| **Un seul mois de test, en changement de régime** | Protocole | Fenêtre unique | Étendre l'évaluation à plus de fenêtres (backtesting) |
| **Choix du LSTM sur une validation qui recoupe une fenêtre de robustesse** | Protocole | Chevauchement des périodes | Séparer strictement validation et robustesse |
| **Aucun modèle ARIMA/SARIMA**, alors que les tests de stationnarité les préparent | Modèles | Choix des familles | Ajouter un ARIMA/SARIMA comme second modèle statistique |
| **Série univariée** sans gaz, vent, demande, météo | Données | Périmètre du cours | Ajouter des variables explicatives |
| **Décomposition additive** inadaptée (variance non constante) | Étape 1.3 | Choix par défaut | Décomposition multiplicative ou passage au logarithme |
| **Tests ADF/KPSS montrés en capture de code**, fichier nommé `DFE.png` | Étape 1.6 | Capture d'une cellule | Tableau dans le README, fichier renommé |
| **Noms de fichiers peu clairs** : `autocoloration.png`, `evaluation.png` (c'est le LSTM) | Dossier `image/` | Noms provisoires | `autocorrelation.png`, `lstm_prevision.png` |
| **Graphiques mêlant français et anglais**, axe jusqu'en 2027 | Plusieurs | Réglages par défaut | Uniformiser les libellés, limiter l'axe |
| **Aucune licence de code** dans le dépôt | Dépôt | Non ajoutée | Ajouter un fichier `LICENSE` (les données restent sous licence NESO) |

> Ces points sont **assumés et documentés** : comprendre pourquoi un modèle gagne, et à quel point, fait partie de la rigueur attendue d'un data scientist.

## 🚀 Exécution

<details open>
<summary><b>☁️ Google Colab (recommandé)</b></summary>

Importer le notebook et `Nord_Pool.csv` dans le même dossier, puis *Exécution → Tout exécuter*.

> Durée indicative : **30 à 45 minutes** (le LSTM domine, notamment dans la robustesse). Mettre `ROLLING_LSTM = False` pour la raccourcir.

</details>

<details>
<summary><b>💻 En local (Python 3.10 ou plus)</b></summary>

```bash
git clone https://github.com/kabangesylvain-ui/prevision-prix-electricite.git
cd prevision-prix-electricite

pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn tensorflow
pip install xgboost   # optionnel : sans lui, seul le Random Forest représente les arbres

jupyter notebook Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb
```

Le notebook cherche `Nord_Pool.csv` dans le dossier courant.

</details>

## 📁 Structure du dépôt

<details>
<summary><b>Afficher l'arborescence</b></summary>

```text
prevision-prix-electricite/
├── Prevision_prix_electricite_N2EX_GB_FINAL_v2.ipynb   # Notebook complet, avec ses sorties
├── Nord_Pool.csv                                        # Données brutes (copie du 02/12/2026)
├── Presentation_Prevision_prix_electricite_N2EX_GB.pptx # Présentation orale (10 min)
├── image/                                               # Graphiques du notebook
│   ├── visualisation.png · saisonnalite.png · decomposition.png
│   ├── periodogramme.png · autocoloration.png · DFE.png
│   ├── reference.png · Holt-Winters.png · RandomForest.png
│   ├── LSTM.png · evaluation.png
│   └── Comparaison.png · Analyse_résidus.png
└── README.md
```

</details>

### Structure du notebook

| # | Partie |
|:-:|--------|
| 0 | Chargement et nettoyage |
| 1 | Analyse exploratoire (statistiques, outliers, décomposition, périodogramme, ACF/PACF, ADF et KPSS) |
| 2 | Protocole du test équitable |
| 3 | Méthodes de référence |
| 4 | Holt-Winters |
| 5 | Random Forest et XGBoost (prévision récursive) |
| 6 | LSTM (diagnostic et choix de la variante sur validation) |
| 7 | Comparaison, résidus, robustesse sur 4 fenêtres, sensibilité au régime de prix |
| 8 | Conclusion (générée à partir des résultats) |

## 🏆 Compétences démontrées

- **Séries temporelles** : décomposition, périodogramme, ACF/PACF, tests ADF et KPSS, lecture de régimes
- **Modélisation comparée** : références, lissage exponentiel, arbres, réseau récurrent
- **Protocole rigoureux** : test caché, validation séparée, prévision récursive, graines fixées
- **Détection de biais** : démonstration chiffrée d'une fuite d'information
- **Diagnostic de modèle** : biais, dispersion et autocorrélation des résidus
- **Esprit critique** : un score n'est pas une preuve, et l'écart avec un modèle trivial est mesuré
- **Reproductibilité** : données figées, notebook avec sorties, exécution Colab
- **Travail en binôme** et présentation orale de 10 minutes

## 🚧 Limites et perspectives

**Limites**

- **Une seule fenêtre principale de 30 jours**, qui tombe sur un mois de changement de niveau.
- **Série univariée**, agrégée en moyenne journalière, sans variables explicatives (gaz, vent, demande, météo).
- **Changement de régime** : la crise de 2021-2022 diffère profondément du reste de la période.
- **LSTM sensible à l'initialisation** ; validation de 30 jours seulement, qui recoupe l'une des fenêtres de robustesse.
- Aucune **comparaison statistique** formelle entre les modèles.

**Perspectives**

- Ajouter un **ARIMA/SARIMA** (les tests de stationnarité le préparaient)
- Tester la significativité des écarts avec un **test de Diebold-Mariano**
- Corriger le **biais** du LSTM et modéliser l'autocorrélation résiduelle
- Étendre le **backtesting** à davantage de fenêtres
- Ajouter des **variables explicatives** (prix du gaz, vent, demande)
- Produire des **intervalles de prévision** plutôt qu'une courbe unique
- Passer à une **décomposition multiplicative** ou à une transformation logarithmique

## 📚 Références

- NESO Data Portal, *Day-Ahead Power Exchange prices (Nord Pool)*, données publiées conformément au règlement (UE) n° 543/2013, sous licence NESO Open Data Licence.
- Cours *Séries temporelles*, Dr. Ameny Rjiba, M2 BDDS, Horizon University (séances 1 à 6).

---

<div align="center">

### 👤 Auteurs

**Martin Kayumba Kabese** · **Sylvain Kabange Mbuya**
Master 2 Big Data & Data Science Engineering · Horizon University

[![GitHub](https://img.shields.io/badge/GitHub-kabangesylvain--ui-181717?logo=github)](https://github.com/kabangesylvain-ui)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:243b55,100:141e30&height=100&section=footer" alt="" width="100%">

</div>
