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

## Sources de données externes

| Fichier | URL exacte | Version |
|---|---|---|
| | | |
