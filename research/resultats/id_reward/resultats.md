[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [Suivant : Spécialisation des drones →](../specialization/resultats.md)

# Q1 : identifiant et récompense mixte

Chiffres et figures générés par `python -m synthesize research/resultats/id_reward` à partir de [synthesis.yaml](synthesis.yaml). La provenance (runs, paramètres, fichiers lus) est dans [sources.md](sources.md). RL : moyenne ± écart-type sur 5 graines. Baselines : un seul run.

## Vue d'ensemble

Tableau complet : [tables/overview.md](tables/overview.md).

<img src="figures/final_coverage_small.png" alt="Couverture finale, petites cartes" width="55%"> <img src="figures/final_coverage_big.png" alt="Couverture finale, grandes cartes" width="55%">

*Couverture finale sur *val* (petites puis grandes cartes), greedy et stochastique.*

## Ablation identifiant × récompense (grandes cartes)

<img src="figures/ablation_id_reward.png" alt="Ablation" width="55%">

*Couverture finale des 4 conditions RL sur les grandes cartes *val*. Teinte claire : sans ID, foncée : avec ID. Trait pointillé : baseline aléatoire.*

## Rapidité d'exploration

Tableau : [tables/speed.md](tables/speed.md).

<img src="figures/coverage_normalised_time.png" alt="Couverture en temps normalisé" width="90%">

*Couverture en fonction du temps normalisé sur *val* (a : petites cartes, b : grandes cartes). T\* = max(N / 4, D), avec N les cases atteignables et D la distance du départ à la case atteignable la plus éloignée : aucune flotte de 4 drones ne peut tout explorer en moins de T\* pas. Tous les épisodes comptent, la couverture restant figée après la fin.*

## Couverture finale par famille de cartes

Tableau : [tables/final_coverage_by_family.md](tables/final_coverage_by_family.md) (moyenne sur les graines, 2 cartes par famille).

## Observations

- **RL contre aléatoire (Q1)** : avec l'arrêt sur stagnation, l'aléatoire ne compense plus son inefficacité par la durée de l'épisode (72.0 % sur les petites cartes, 30.1 % sur les grandes). Toutes les combinaisons condition × mode le dépassent de plus de 5 points, sauf une : MLP, récompense groupée, greedy sur les grandes cartes (34.5 % contre 30.1 %). L'écart maximal est de 27.3 points sur les petites cartes (MLP + ID, mixte, stochastique : 99.3 %) et de 59.8 points sur les grandes (MLP, mixte, stochastique : 89.9 %).
- **Aléatoire vers l'avant** : depuis le correctif du 30/11 (même priorité pour avancer et tourner, demi-tour en dernier recours), il atteint 98.0 % sur les petites cartes et 90.2 % sur les grandes, au niveau de la meilleure condition RL (99.3 % et 89.6 %) et au-dessus du suivi de mur. Sa seule faiblesse nette est `comb` (93.4 % et 71.1 %). L'ancienne version, qui préférait avancer, se bloquait dans les boucles et les peignes (65.7 % et 30.5 %). Il a été réévalué seul : ses épisodes n'ont pas de colonne pour 90 %.
- **RL contre suivi de mur** : sur les petites cartes, la meilleure condition (MLP + ID, mixte, stochastique) dépasse la main gauche de 7.1 points (99.3 % contre 92.2 %), atteint 90 % presque deux fois plus vite (50 pas contre 94) et résout presque deux fois plus d'épisodes (81.6 % contre 43.3 %). Sur les grandes cartes, les deux conditions à récompense mixte en stochastique dépassent le suivi de mur d'environ 10 points (89.6 à 89.9 % contre 78.2 à 79.5 %), avec deux fois plus d'épisodes à 90 % (64.6 à 70.7 % contre 31.9 %). Le suivi de mur garde l'avantage sur `comb` (100 %), un arbre qu'il parcourt entièrement, et résout autant d'épisodes complets (14.3 %) que la meilleure condition RL sur ce critère.
- **Greedy contre stochastique** : le greedy est toujours moins bon, surtout sur les grandes cartes (34.5 à 73.2 %), où il reste sous le suivi de mur. Sans mémoire, une politique déterministe tourne en boucle ; le bruit de l'échantillonnage sert de mécanisme d'échappement.
- **Identifiant** : l'ID améliore le greedy dans les deux récompenses (grandes cartes : 34.5 → 56.5 % en groupée, 39.7 → 73.2 % en mixte), ce qui va dans le sens de l'hypothèse d'un biais de direction propre à chaque drone. En stochastique, le gain en couverture est faible (+0.4 à +2.0 points, et -0.3 sur les grandes cartes en mixte), mais l'ID réduit le nombre de pas pour 90 % sur les grandes cartes (1404 → 1232 en groupée, 1261 → 921 en mixte).
- **Récompense mixte** : meilleure que la groupée dans les 8 comparaisons de couverture, en particulier sur les grandes cartes en stochastique (78.9 → 89.9 % sans ID, 80.9 → 89.6 % avec ID).
- **Meilleure condition RL** : MLP + ID, récompense mixte, stochastique (99.3 % ± 0.1 sur les petites cartes, 89.6 % ± 1.1 sur les grandes ; 50 et 921 pas pour 90 %). Sur les grandes cartes, elle atteint 90 % aussi vite que le suivi de mur (921 contre 892 à 930 pas), mais deux fois plus souvent. En couverture finale, l'aléatoire vers l'avant fait jeu égal avec elle (90.2 % contre 89.6 %).
- **Familles difficiles** : sur les grandes cartes, `bottleneck` reste la plus dure pour le RL en stochastique (57.7 à 82.8 %).

---

[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [Suivant : Spécialisation des drones →](../specialization/resultats.md)
