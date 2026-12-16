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
