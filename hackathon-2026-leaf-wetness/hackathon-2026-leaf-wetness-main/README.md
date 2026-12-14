# Hackathon 2026 — Durée d'humectation foliaire (IMT Mines Alès / INRAE)

Prédire la **durée d'humectation foliaire journalière** (heures/jour) aux stations
météo INRAE AgroClim à partir de variables météo standard (température, humidité,
pluie, vent, rayonnement) et de sources externes.

Sujet complet : [`docs/Hackathon_sujet.pdf`](docs/Hackathon_sujet.pdf)
Compétition Kaggle : https://www.kaggle.com/t/67d5a9bb422742799005c8b9449446e5

## Structure

```
data/          données Kaggle + sources externes (non versionné)
docs/          sujet, rapport
notebooks/     exploration
src/           code (classe Model : fit / predict)
submissions/   fichiers de soumission Kaggle (non versionné)
```

## L'essentiel du sujet

- **Données** : 53 stations (49 métropole, 4 outre-mer), 2015–2026, pas journalier
  (filtré) et horaire (non filtré).
- **Découpage** : 39 stations d'entraînement, 14 stations de test (2 par type de
  climat). Années de test : **2024 et 2026**.
- **Métrique** : MAE sur les 14 stations de test pendant les années de test.
  Score public sur 7 stations, score privé (classement final) sur les 7 autres.
- **Soumissions** : 3 par jour, 6 le jeudi 17/12 (remise à zéro à 1h, heure de Paris).

## Règles à ne pas enfreindre

- Aucune donnée mesurée aux **stations de test** (toute variable, toute année)
  pour entraîner ou régler les modèles.
- Aucune donnée des **années de test** (2024, 2026), quelle que soit la source,
  pour entraîner ou régler : elles ne servent qu'à calculer les prédictions.
- Aucune source externe contenant des mesures d'humectation foliaire.
- Utiliser la version des données distribuée sur Kaggle, pas le jeu public.
- Pour chaque fichier externe : noter **URL exacte et version** (voir ci-dessous).

## Contraintes sur le code

- Une classe `Model` avec `fit` et `predict`, selon le kit Kaggle (onglet Data).
- Chaque contribution originale = un **paramètre booléen du constructeur**
  (les organisateurs relancent le code avec chaque contribution désactivée).
- Budget d'entraînement : **6 h maximum** (conteneur avec GPU T4).

## Livrables et échéances

| Quoi | Quand |
|---|---|
| Rapport (5 pages max) | jeudi 17/12/2026, 16:00 |
| Code + soumission Kaggle finale sélectionnée | jeudi 17/12/2026, 23:59 |
| Soutenances | vendredi 18/12/2026 |

Le rapport doit contenir : prétraitement, modèles, résultats ; une section
*Original contributions* (3 items max, < 150 mots chacun) suivie d'une étude
d'ablation ; une section *Declaration of the use of generative AI*.

Notation sur 40 : rapport + oral 20, classement 10, originalité 10.

## Code

```
src/model.py            classe Model (fit / predict) + les 3 contributions originales
src/evaluate.py         validation croisée par station (données d'entraînement uniquement) + ablation
src/make_submission.py  entraîne sur data/train, prédit data/test, écrit le CSV Kaggle
src/make_synthetic.py   données factices au format Kaggle, pour tester que le code tourne
tests/test_model.py     18 tests (physique, absence de fuite, drapeaux, format) : pytest -q tests/
docs/rapport/main.tex   rapport LaTeX (Overleaf), valeurs à compléter en rouge (\tbd)
```

Budget mesuré à taille réelle (données synthétiques, 39 stations × 10 ans) : ~13 min sur 2 cœurs CPU, ~4 Go RAM.

```bash
pip install lightgbm numba scikit-learn pandas scipy
# placer les données Kaggle dans data/ (train/, test/, sample_submission.csv)
python src/make_submission.py --data data --out submissions/full.csv
python src/evaluate.py data/train --folds 4 --ablation --out results/ablation.csv
# soumissions d'ablation (jeudi) :
python src/make_submission.py --out submissions/no_c1.csv --no-leaf_water_balance
python src/make_submission.py --out submissions/no_c2.csv --no-hourly_disaggregation
python src/make_submission.py --out submissions/no_c3.csv --no-adaptive_rh_saturation
```

**Base (toujours active)** : nettoyage des pannes de capteur (dh bloqué à 0 ou 24 h pendant
≥ 7 jours, 0 h un jour à ≥ 10 mm de pluie), variables journalières + point de rosée,
i1n − Td (minimum au ras du sol vs point de rosée), pluie J−1 / J+1 (rr cumulé 6h–6h),
saisonnalité, coordonnées, agrégats horaires ; LightGBM objectif L1 (= MAE), sortie bornée [0, 24].

## Original contributions (brouillon pour le rapport)

**C1 — Simulateur physique de réservoir d'eau foliaire (`leaf_water_balance`).**
Au pas horaire, la feuille est modélisée comme un petit réservoir : la pluie et la rosée le
remplissent, l'évaporation le vide. Le flux combine un terme aérodynamique (vent × déficit de
pression de vapeur à la température de la feuille) et un terme radiatif (rayonnement global).
La température de feuille est approchée par la température non abritée à 50 cm (i5), qui
capte le refroidissement radiatif nocturne responsable de la rosée. Les 7 paramètres sont
calibrés (Nelder-Mead, MAE) sur l'humectation horaire h des seules stations d'entraînement.
Le modèle physique fournit des heures humides simulées, la réserve maximale et l'humectation
« sans pluie » (rosée), utilisées comme variables par le modèle appris : un hybride physique/ML.

**C2 — Désagrégation horaire de la cible (`hourly_disaggregation`).**
Plutôt que d'apprendre seulement dh journalier, un LightGBM horaire (entropie croisée sur h ∈ [0, 1])
apprend l'état humide heure par heure, avec un contexte temporel (pluie des heures précédentes,
heures depuis la dernière pluie, humidité décalée). La somme des probabilités horaires sur la
journée est empilée dans le modèle journalier. Les prédictions utilisées pour l'entraînement
sont hors-échantillon (GroupKFold par station), sans fuite. On exploite ainsi ~24× plus
d'exemples d'entraînement et la dynamique intra-journalière (rosée nocturne vs pluie).

**C3 — Calibration adaptative de la saturation des hygromètres (`adaptive_rh_saturation`).**
Les capteurs d'humidité saturent souvent entre 92 et 98 % au lieu de 100 %, si bien qu'un
seuil fixe (HR ≥ 90 %) n'a pas le même sens d'une station à l'autre — or les stations de test
sont inconnues. Pour chaque station, le niveau de saturation est estimé à partir de ses seules
entrées (quantile 0,9 des maxima journaliers d'HR sur une fenêtre centrée de 61 jours, borné à
[88, 100]). L'HR est remise à l'échelle avant le calcul du point de rosée, et des variables
« distance à la saturation » sont ajoutées. La cible n'est jamais utilisée.

## Sources de données externes

| Fichier | URL exacte | Version |
|---|---|---|
| | | |
