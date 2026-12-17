# Essais d'amélioration de la v4

Validation croisée par station, moyenne des MAE des 35 stations de métropole. Effet = variante − v4 (négatif : mieux),
± erreur type de la différence appariée entre stations. Gardée si l'effet 2021–2025 dépasse une erreur type et si toutes
les années ne perdent pas plus de 0,005 h. Banc rapide : nettoyage et réseau direct de la v4 repris tels quels
(`experiments/bench.py`, `experiments/analyse.py`).

Le modèle par défaut de la branche redonne exactement la v4 (échantillon du kit, un fil, écart maximal 0).

| Idée | Paramètre | MAE 2021–2025 | Effet ± ES | MAE toutes années | Effet | Temps de fit | Décision | Commentaire |
|---|---|---|---|---|---|---|---|---|
| B3 Poids égal par climat | `station_weights` | – | – | – | – | – | écartée | climat lu sur la carte du sujet : 12 stations témoins justes sur 14, classes rares portées par 1 ou 2 stations douteuses |
| D1 Validation adversariale | – | – | – | – | – | – | non lancée | entraînerait un classifieur sur les entrées de 2024/2026, réservées au calcul des prédictions (sujet, section 5) |
| A2 Médiane des trois modèles | `blend="median"` | 2.369 | +0.0086 ± 0.0033 | 2.901 | −0.0101 | nul | rejetée | calculé sur les prédictions de la v4 |
| A4 Deux seuils (< 0,3 h → 0 ; > 23 h → 24) | `snap_low`, `snap_high` | 2.356 | −0.0043 ± 0.0007 | 2.909 | −0.0026 | nul | **gardée** | soumis le 16/12 : 2,42764 contre 2,43192 |
| Phénomènes Météo-France (brouillard, brume, gelée, verglas, orage, grêle, neige) | – | – | +0.026 ± 0.012 | – | +0.009 | – | rejetée | correcteur sur la v4 ; rosée et humectation jamais lues |
| État du capteur deviné (mer, saison, météo, autres instruments) | – | – | +0.002 ± 0.002 | – | +0.003 | – | rejetée | état connu : −0,157 h, mais imprévisible sur une station inconnue (AUC 0,66 à 0,69) |
| A1 Classe extrême si P > 0,6 | `zero_threshold`, `full_threshold` | 2.353 | −0.0054 ± 0.0009 | 2.909 | −0.0014 | nul | non retenue | passe le critère, mais équivalente à A4, moins stable toutes années |
| A3 Mélange appris (régression quantile) | – | 2.354 | −0.0043 ± 0.0038 | 2.924 | +0.0144 | nul | rejetée | |
| A3 Mélange appris (LightGBM) | – | 2.376 | +0.0174 ± 0.0052 | 2.924 | +0.0137 | nul | rejetée | |
| **B8 Capteur résistif simulé, arbres horaires** | `simulated_sensor=True` | 2.340 | **−0.0181 ± 0.0074** (22/35) | 2.902 | −0.0083 ± 0.0053 | à mesurer | **gardée** | avec A4 : −0.0225 ± 0.0075 (24/35), toutes années −0.0109 ± 0.0054 |
| B8 Capteur simulé aussi dans le réseau horaire | `simulated_networks=True` | 2.333 | −0.0256 (dont −0.0075 ± 0.0035 de plus que les arbres seuls) | 2.903 | +0.0009 de plus | +1 h pour 5 groupes | rejetée | sous la barre de 0,01 h fixée le 16/12 |
| B9 Nettoyage des étiquettes aussi dans les arbres horaires (avec capteur simulé) | `hourly_cleaning="trees"` | 2.330 (avec seuils) | −0.0064 ± 0.0049 de plus que B8 + A4 (23/35) | 2.902 | +0.0032 ± 0.0052 | une seconde passe d'arbres horaires | rejetée | −0,24 h sur le banc allégé, mais le modèle du jour corrigeait déjà ce biais |
| B8 Second capteur simulé, calibré | `calibrated_sensor=True` | 2.337 (avec seuils) | +0.0009 ± 0.0030 de plus que B8 + A4 (17/35) | 2.899 | −0.0001 ± 0.0023 | une simulation de plus | rejetée | −0,016 h sur le banc allégé, rien dans le modèle complet |
| B1 Moyenne des modèles croisés, arbres horaires | `fold_average` | 2.353 | −0.0012 ± 0.0011 (22/35) | 2.908 | +0.0008 ± 0.0008 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B1 Moyenne des modèles croisés, réseau horaire | `fold_average` | 2.352 | −0.0014 ± 0.0021 (21/35) | 2.910 | +0.0032 ± 0.0018 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B1 Moyenne des modèles croisés, arbres et réseau | `fold_average` | 2.351 | −0.0031 ± 0.0025 (20/35) | 2.911 | +0.0037 ± 0.0022 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B1 Moyenne des modèles croisés, arbres du jour | `fold_average` | 2.355 | +0.0008 ± 0.0009 (20/35) | 2.907 | −0.0000 ± 0.0007 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B4 Feuilles d'au moins 200 jours | `daily_params` | 2.353 | −0.0011 ± 0.0008 (18/35) | 2.907 | −0.0002 ± 0.0007 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B4 Feuilles d'au moins 400 jours | `daily_params` | 2.354 | −0.0001 ± 0.0013 (24/35) | 2.907 | +0.0002 ± 0.0010 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B4 Seuils de coupe au hasard | `daily_params` | 2.358 | +0.0046 ± 0.0025 (15/35) | 2.910 | +0.0029 ± 0.0016 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B4 Lissage des chemins, 1 | `daily_params` | 2.354 | −0.0001 ± 0.0007 (20/35) | 2.907 | −0.0001 ± 0.0006 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B4 Lissage des chemins, 10 | `daily_params` | 2.354 | +0.0003 ± 0.0009 (16/35) | 2.907 | +0.0000 ± 0.0006 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B5 Perte de Huber | `daily_params` | 2.355 | +0.0013 ± 0.0012 (17/35) | 2.907 | +0.0003 ± 0.0011 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B5 Perte de Huber et contraintes de monotonie | `monotone` | 2.359 | +0.0054 ± 0.0019 (8/35) | 2.908 | +0.0009 ± 0.0019 | – | rejetée | seuils A4 des deux côtés (référence 2.354 et 2.907) ; sous la barre de 0,01 h |
| B2 Sans la position (latitude, longitude, altitude selon `use_location`) | `use_location=False` | 2.372 | +0.0181 ± 0.0059 (13/35) | 2.920 | +0.0129 ± 0.0060 | – | rejetée | seuils A4 des deux côtés |
| B6 Distance à la mer dans les modèles du jour | `sea_distance=True` | 2.355 | +0.0012 ± 0.0038 (21/35) | 2.909 | +0.0017 ± 0.0026 | – | rejetée | seuils A4 des deux côtés |
| B6 Distance à la mer à la place de la position | `sea_distance=True, use_location=False` | 2.364 | +0.0106 ± 0.0059 (15/35) | 2.921 | +0.0141 ± 0.0059 | – | rejetée | seuils A4 des deux côtés |
| C2 Variables sur la fréquence des pluies | `poisson_features=True` | 2.355 | +0.0009 ± 0.0015 (14/35) | 2.907 | −0.0002 ± 0.0013 | – | rejetée | seuils A4 des deux côtés |

## Score public de la v5 (v4 + B8 arbres + A4)

Soumise le 16/12 : 2,44316, contre 2,42764 pour la v4 avec seuils, alors que la validation annonçait −0,018 ± 0,008.
Seulement 7 stations, donc pas une preuve, mais une alerte. Contrôle prévu avant toute décision : validation complète de la
v4 et de la v5 sur un autre découpage des stations (`scripts/cv.py --seed 2`), avec aussi la moyenne des deux versions
(découpage 1 : −0,0145 ± 0,0038 contre v4 + seuils, 26/35 ; idée venue après le score public).

Verdict du contrôle (découpage 2, modèle complet réentraîné, seuils des deux côtés) : la v5 est confirmée.

| Version | 2021–2025 | Effet contre v4 | Toutes années | Effet |
|---|---|---|---|---|
| v4 + seuils | 2.356 | – | 2.907 | – |
| v5 | 2.333 | −0.0235 ± 0.0088 (24/35) | 2.898 | −0.0089 ± 0.0058 |
| Moyenne v4 et v5 | 2.338 | −0.0185 ± 0.0045 (28/35) | 2.896 | −0.0107 ± 0.0030 |

## Assemblage de variantes (découpage 1, seuils des deux côtés)

Les variantes rejetées seules se complètent. Choisi parmi 31 combinaisons : à confirmer sur le découpage 2 avant toute décision.

| Moyenne de | 2021–2025 | Effet contre v4 | Toutes années | Effet |
|---|---|---|---|---|
| capteur dans arbres et réseau + capteur avec heures nettoyées | 2.319 | −0.0346 ± 0.0075 (28/35) | 2.892 | −0.0150 ± 0.0064 |
| les cinq versions | 2.326 | −0.0282 ± 0.0059 (30/35) | 2.891 | −0.0161 ± 0.0046 |

## Modèles du jour : contexte de la station (découpage 1, seuils des deux côtés)

Effets contre la référence de la première ligne (`daily_context.py`). Contre la v4 avec seuils, la v6 gagne
0,0425 ± 0,0100 h (28/35) sur 2021–2025 et 0,0330 ± 0,0080 h toutes années.
**Contrôle sur le découpage 2 (modèle complet réentraîné) : 2.311 contre 2.356, soit −0,0449 ± 0,0099 h (29/35) ; toutes années
2.878 contre 2.907, −0,0286 ± 0,0071 h (27/35). v6 confirmée.** Entraînement final : 2 698 s (45 min) sur la T4.

| Version | 2021–2025 | Effet | Toutes années | Effet |
|---|---|---|---|---|
| Référence : capteur simulé dans les arbres et le réseau horaires | 2.329 | – | 2.899 | – |
| Jours voisins (`next`) | 2.326 | −0.0039 ± 0.0016 (24/35) | 2.893 | −0.0068 ± 0.0029 |
| Niveau du capteur d'humidité (`hum`) | 2.323 | −0.0068 ± 0.0043 (23/35) | 2.888 | −0.0114 ± 0.0040 |
| Second jeu de prédictions horaires (`stack`) | 2.320 | −0.0098 ± 0.0040 (24/35) | 2.890 | −0.0089 ± 0.0037 |
| **Les trois (`all`), option `station_context`, v6** | **2.311** | **−0.0182 ± 0.0056 (25/35)** | **2.874** | **−0.0254 ± 0.0048** |
| Années avant 2019 retirées (`w0`) | 2.333 | +0.0034 ± 0.0031 | 2.921 | +0.0220 ± 0.0037 |
| Années avant 2019 à 0,1 (`w10`) | 2.330 | +0.0010 ± 0.0019 | 2.910 | +0.0109 ± 0.0020 |
| Poids plein depuis 2021 (`r2021`) | 2.329 | −0.0001 ± 0.0042 | 2.890 | −0.0091 ± 0.0031 |
| `all` + sorties du capteur simulé par jour | 2.314 | −0.0154 ± 0.0055 | 2.875 | −0.0243 ± 0.0051 |
| `all` + heures autour du jour | 2.314 | −0.0159 ± 0.0060 | 2.875 | −0.0247 ± 0.0053 |
| `all` + état des autres instruments | 2.313 | −0.0161 ± 0.0069 | 2.867 | −0.0325 ± 0.0059 |
| `all` + ces trois groupes | 2.315 | −0.0143 ± 0.0075 | 2.868 | −0.0314 ± 0.0063 |
| `all`, poids plein depuis 2021 | 2.312 | −0.0179 ± 0.0083 | 2.867 | −0.0329 ± 0.0063 |
| `all`, apprentissage plus lent, arbres plus petits, ou moins de variables par arbre | 2.312 à 2.313 | −0.0163 à −0.0170 | 2.875 à 2.876 | −0.0232 à −0.0245 |

## Réseau direct enrichi (découpage 1, arbres de la v6, poids 0,5 / 0,3 / 0,2)

Effets contre la v6 (2.311 et 2.874). Rejeté : sous la barre de 0,01 h (`direct_context.py`).

| Entrées ajoutées au réseau direct | Réseau seul, 2021–2025 | Ensemble, 2021–2025 | Toutes années |
|---|---|---|---|
| aucune (v6) | 2.420 | 2.311 | 2.874 |
| capteur simulé | 2.382 | 2.307 (−0.004) | 2.871 |
| + plafond du capteur d'humidité | 2.374 | 2.305 (−0.006) | 2.871 |
| + prédictions horaires | 2.347 | 2.306 (−0.005) | 2.867 |

## Capteur résistif simulé : banc allégé

Arbres horaires réduits (35 % des heures depuis 2018), erreur sur la somme des 24 heures, station évaluée exclue.
Ce ne sont pas des effets sur le score final. Moyenne de trois découpages des stations (3, 11, 12), erreur type environ 0,02 h
(`sensor_calibration.py`, `sensor_controls.py`).

| Version | Effet (h) | Stations améliorées |
|---|---|---|
| Simple, constantes fixées d'avance | −0,074 | 24 à 27 / 35 |
| Calibrée sur les autres stations | −0,070 | 26 à 28 / 35 |
| Trois calibrées | −0,068 | 26 à 27 / 35 |
| Simple + calibrée | −0,091 | 27 à 29 / 35 |
| Contrôle : sans ions (eau et gel) | −0,002 | 17 à 22 / 35 |
| Contrôle : même sel partout | −0,028 | 30 à 31 / 35 |
| Contrôle : distances à la mer mélangées | +0,003 (de −0,005 à +0,012) | 15 à 22 / 35 |
