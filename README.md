# Analyse et prédiction du salaire net médian des diplômés de Master en France

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13%2B-blue?style=flat-square&logo=python" alt="Python 3.13+"/>
  <img src="https://img.shields.io/badge/Source-data.gouv.fr-red?style=flat-square" alt="data.gouv.fr"/>
  <img src="https://img.shields.io/badge/Package_Manager-uv-purple?style=flat-square" alt="uv"/>
  <img src="https://img.shields.io/badge/ML-scikit--learn-orange?style=flat-square&logo=scikit-learn" alt="scikit-learn"/>
</p>



## Problématique

> Dans quelle mesure les conditions d'insertion professionnelle, le domaine académique et la localisation géographique permettent-ils d'expliquer et de prédire le salaire net mensuel médian des diplômés de Master en France ?

## Données

Les données proviennent de l'enquête nationale sur l'**[« Insertion professionnelle des diplômés de Master en universités et établissements assimilés »](https://www.data.gouv.fr/datasets/insertion-professionnelle-des-diplomes-de-master-en-universites-et-etablissements-assimil-0)**, produite par le Ministère de l'Enseignement supérieur et de la Recherche (SIES) et publiée sur data.gouv.fr. 
- **Taille :** 19 603 lignes × 35 colonnes, promotions de 2010 à 2020, observées à 18 et à 30 mois après le diplôme.
- **Unité d'observation :** une formation (établissement × discipline) pour une année et un délai donnés.
- **Variable cible :** `salaire_net_median_des_emplois_a_temps_plein` (€/mois). Elle n'est publiée que pour 8 262 lignes (42 %), qui sont les seules conservées ; la cible n'est jamais imputée.
- **17 variables explicatives :** domaine, discipline, académie, année, délai après le diplôme, indicateurs d'insertion (taux d'insertion, emplois stables, à temps plein, cadres), contexte régional (salaire médian régional, taux de chômage régional, emplois hors région), composition du public (part de femmes, de boursiers) et paramètres de l'enquête (taux et nombre de réponses, poids de la discipline).
- **Variables écartées :** le salaire brut annuel estimé (fuite de données), les colonnes à plus de 80 % de valeurs manquantes, les quartiles régionaux et les variables redondantes.

Une copie figée de la base (5,3 Mo, téléchargée le 7 décembre 2026) est conservée dans `data/insertion_master.csv` pour garantir la reproductibilité.

## Méthodologie

1. **Nettoyage et EDA :** typage, valeurs manquantes, distribution de la cible, corrélations, analyse du **biais de sélection** (quelles formations publient un salaire ?).
2. **Validation sans fuite de données :** une même formation apparaît sur plusieurs années. Un premier découpage aléatoire plaçait 98,4 % des lignes du test dans des formations déjà vues en train. Le découpage final est un `GroupShuffleSplit` (80/20) par groupe établissement × discipline, et la validation croisée utilise un `GroupKFold` (K = 5).
3. **Pipeline scikit-learn :** imputation, standardisation et encodage one-hot dans un `ColumnTransformer`, ajustés uniquement sur le train.
4. **Modèles :** baseline (médiane), régression linéaire, Ridge, Lasso, Random Forest ; réglage par `GridSearchCV` (Ridge) et `RandomizedSearchCV` (Random Forest), affiné par des courbes de validation en validation croisée par groupes pour `alpha` (Ridge, valeur retenue : 38,3) et pour le nombre d'arbres (Random Forest, valeur retenue : 300).
5. **Interprétation :** comparaison par blocs de variables (académique, géographique, insertion), importance par permutation, erreurs par tranche de salaire et par domaine.

## Résultats principaux

Performances sur le jeu de test (1 711 formations inédites) :

| Modèle | R² | RMSE (€) | MAE (€) |
|---|---|---|---|
| Baseline (médiane) | -0,004 | 247,8 | 200,5 |
| Ridge optimisé | 0,822 | 104,5 | 78,9 |
| **Random Forest optimisé** | **0,859** | **93,0** | **66,9** |

En validation croisée par groupes, le Random Forest atteint un R² d'environ 0,805 : la performance se situe entre 0,80 et 0,86 selon l'échantillon.

Réponse à la problématique (Random Forest, R² en validation croisée) :

| Variables utilisées | R² CV |
|---|---|
| Domaine et discipline seuls | 0,30 |
| Localisation seule | 0,00 |
| Domaine + localisation | 0,56 |
| + indicateurs d'insertion | 0,79 |
| Toutes les variables | 0,81 |

- Le **domaine** est plus informatif que la localisation, qui seule n'a aucun pouvoir prédictif, et il figure parmi les cinq premiers déterminants par importance par permutation (son rang exact dépend de la configuration du modèle).
- La **localisation** ne prédit rien seule, mais améliore la prédiction une fois la filière connue ; elle agit surtout par le niveau de salaire régional, peu par l'académie.
- Les **indicateurs d'insertion** apportent le gain le plus fort, mais ils sont issus de la même enquête que le salaire : ils traduisent des phénomènes concomitants, pas des causes.

## Limites

- **Biais de sélection :** seules les formations de taille suffisante publient un salaire (nombre médian de réponses : 97 contre 17), plus souvent en Droit-économie-gestion et en Masters enseignement. Les résultats ne s'étendent pas à tous les Masters.
- **Tirage vers la moyenne :** le modèle surestime les bas salaires et sous-estime les hauts (+206 € en moyenne au-delà de 2 400 €).
- **Données agrégées :** les résultats décrivent des écarts entre formations, pas des salaires individuels.
- **Précision du R² test :** environ ± 0,02 selon les hyperparamètres retenus.
- **Stabilité du classement des variables :** testé avec deux configurations quasi équivalentes du Random Forest, les cinq mêmes variables arrivent en tête, mais leur ordre change (le domaine est 2ᵉ ou 5ᵉ).

## Structure du dépôt

```
.
├── base.ipynb               # Notebook complet (EDA, modélisation, interprétation)
├── base.html                # Export HTML du notebook
├── base.pdf                 # Export PDF du notebook
├── data/
│   └── insertion_master.csv # Copie figée des données (téléchargées le 7 décembre 2026)
├── pyproject.toml           # Dépendances (gérées avec uv)
├── uv.lock                  # Versions figées
└── README.md
```

## Reproduire les résultats

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
git clone <url-du-depot>
cd <nom-du-depot>
uv sync
```

Ouvrir ensuite `base.ipynb` (VS Code ou JupyterLab, avec le noyau Python de l'environnement `.venv`) et exécuter **Run All**. Les données sont lues dans `data/insertion_master.csv` (si le fichier est absent, le notebook le télécharge depuis data.gouv.fr). Toutes les graines aléatoires sont fixées (`random_state=42`).

## Utilisation de l'IA

Nous avons utilisé l'assistant Claude (Anthropic) comme aide, sous notre responsabilité :

- **Réflexion sur la démarche :** discussion du choix des modèles et des métriques, de la validation par groupes pour éviter la fuite de données et de l'analyse du biais de sélection.
- **Aide au code :** suggestions pour le pipeline scikit-learn, les courbes de validation et l'importance par permutation. Nous avons exécuté tout le code nous-mêmes et corrigé les erreurs.
- **Aide à la rédaction :** reformulation des commentaires analytiques et du README, relecture de la cohérence entre les textes et les sorties du notebook, mise en forme de la présentation.
- **Vérification :** tous les chiffres présentés viennent de l'exécution du notebook (graine fixée, `Restart & Run All`). 
- **Limites :** l'IA peut se tromper. Chaque résultat et chaque affirmation ont été relus par l'équipe, et les choix finaux restent les nôtres.

## Auteurs

- **Kenny Jean-Elie**
- **Ndèye Fatou Diop**
- **Grace Adjamagni**

*Projet réalisé dans le cadre du Master 2 MECEN (Tours), cours de Machine Learning.*

