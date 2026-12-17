# Hackathon 2026 — Durée d'humectation foliaire (IMT Mines Alès / INRAE)

Prédire la **durée d'humectation foliaire journalière** (heures/jour) aux stations
météo INRAE AgroClim à partir de variables météo standard (température, humidité,
pluie, vent, rayonnement) et de sources externes.

Sujet complet : [`docs/Hackathon_sujet.pdf`](docs/Hackathon_sujet.pdf)
Compétition Kaggle : https://www.kaggle.com/t/67d5a9bb422742799005c8b9449446e5

## Structure

```
data/                  données Kaggle (non versionné)
  train/               39 stations : stations.csv, daily/, hourly/
  test/                53 stations, années de test, dh et h vides
  sample_submission.csv
  code_kit/            kit d'origine + petit jeu d'essai (sample/)
docs/                  sujet, README du kit (code_kit_README.md)
  report/              rapport LaTeX (report.tex, report.pdf), figures, chiffres générés
  presentation/        diapositives de soutenance (export Canva en PDF et PPTX), script des figures
notebooks/             exploration
src/                   dossier à rendre
  model.py             classe Model : modèles horaires empilés dans un mélange de modèles journaliers
  neural.py            réseau horaire (PyTorch, processus séparé)
  direct.py            réseau journalier direct (PyTorch, processus séparé)
  features.py          lecture des données et construction des variables
  requirements.txt     versions exactes
run.py                 script du kit, utilisé par les organisateurs pour relancer le code
scripts/
  cv.py                validation croisée par station (stations entières mises de côté)
  report_numbers.py    extrait les chiffres du rapport depuis les logs de validation
  make_figures.py      figures du rapport (demande matplotlib, hors requirements)
submissions/           fichiers de soumission Kaggle (non versionné)
```

## Mise en route

```bash
# données (compétition Kaggle : hackathon-2-ia-2026, jeton d'API requis)
kaggle competitions download hackathon-2-ia-2026 -p data && unzip -q data/*.zip -d data

# environnement
uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r src/requirements.txt

# vérification sur le jeu d'essai du kit
.venv/bin/python run.py --team src --train data/code_kit/sample/train \
    --test data/code_kit/sample/test --out submissions/sample_check.csv

# entraînement complet
.venv/bin/python run.py --team src --train data/train --test data/test --out submissions/pred.csv
```

Le fichier produit par `run.py` a les colonnes `station_id,date,dh` ; Kaggle attend
`id,dh` avec `id = <station_id>_<date>` (voir `data/sample_submission.csv`).

## Modèle

Version actuelle : **v4** (validation 2,361 h sur 2021–2025, score public 2,432 h, entraînement 27 min sur T4).
Chaque élément est désactivable par un paramètre booléen de `Model` :

- `hourly_stacking` : modèle de l'humectation heure par heure, empilé dans le modèle journalier ;
- `neural_hourly` : réseau de neurones horaire, empilé avec les arbres (`src/neural.py`) ;
- `direct_gru` et `distribution_model` : deux autres modèles du jour, moyennés avec le premier (`src/direct.py`) ;
- `label_cleaning` : périodes de capteur défaillant écartées de l'entraînement ;
- `physical_features`, `hourly_features`, `recent_weighting` : variables physiques, agrégats horaires, poids des années.

```bash
.venv/bin/python scripts/cv.py                                   # validation croisée, modèle complet
.venv/bin/python scripts/cv.py --params '{"label_cleaning": false}'   # ablation
cd docs/report && tectonic report.tex                            # compile le rapport
```

Résultats et détails : `docs/report/report.pdf`.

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

## Sources de données externes

Aucune : le modèle n'utilise que les données distribuées sur Kaggle (pas de fichier
`external_data.md`). Les sources testées puis écartées (ERA5, SIM2, satellite, MODIS,
Météo-France) sont listées dans le rapport.

## Répartition des tâches

À compléter par l'équipe (initiales). L'usage de l'IA générative est déclaré dans le rapport.

| Tâche | Qui |
|---|---|
| Exploration des données, repérage des pannes de capteur | |
| Variables horaires, physiques et table journalière | |
| Nettoyage des étiquettes, pondération des années récentes | |
| Contribution 1 : arbres horaires empilés | |
| Contribution 2 : réseau horaire (CNN + GRU) | |
| Contribution 3 : distribution, réseau direct, poids 50/30/20 | |
| Simulateur de réservoir d'eau sur la feuille | Ethan |
| Validation croisée par station et ablations | |
| Modèles, données externes et variables testés puis écartés | |
| Analyse de l'erreur, soumissions Kaggle | |
| Rapport, figures, diapositives, note explicative | |
| Recherche bibliographique, vérification des règles et des livrables | |
