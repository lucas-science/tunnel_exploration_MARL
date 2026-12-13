[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [← Précédent : Spécialisation des drones](../specialization/resultats.md)

# Que transmet la communication apprise ?

Chiffres et figures générés par `python -m synthesize research/resultats/communication` à partir de [synthesis.yaml](synthesis.yaml). La provenance (runs, paramètres, fichiers lus) est dans [sources.md](sources.md). Moyenne ± écart-type sur 5 graines, 30 épisodes par carte de *val*.

## Protocole

Le signal qu'un drone reçoit d'une direction mélange deux informations : la présence d'un drone dans cette direction à moins de 6 cases de tunnel (le routage, qui contourne les virages), et le message de ce drone. Pour les séparer, les politiques entraînées avec communication sont rejouées sur les mêmes épisodes en remplaçant les messages (*python -m analyze ablation runs/<exp>*), la version avec les vrais messages (*@none*) étant jouée dans la même passe :

- *messages permutés* : à chaque pas, les messages sont tirés au hasard parmi ceux de tous les drones de tous les épisodes. La présence et la distribution des messages sont gardées, le contenu ne correspond plus à l'émetteur.
- *message constant* : chaque drone envoie la moyenne des messages du pas. Seule la présence reste.
- *silence* : tous les messages valent 0. Le drone ne reçoit plus rien, ni présence ni contenu.

La référence sans communication est ExperienceClassiqueMLPMixte (même récompense mixte, mêmes options, sans canal). Il n'existe pas de modèle avec diagonales sans communication : la même référence sert pour les deux expériences.

## Ablation des messages

Tableau complet : [tables/overview.md](tables/overview.md).

<img src="figures/message_ablation_small.png" alt="Ablation des messages, petites cartes" width="45%"> <img src="figures/message_ablation_big.png" alt="Ablation des messages, grandes cartes" width="45%">

*Couverture finale sur *val* (petites puis grandes cartes) d'ExperienceBasicCommunication selon les messages reçus, comparée au modèle sans communication.*

<img src="figures/message_ablation_diagonal_small.png" alt="Ablation des messages avec diagonales, petites cartes" width="45%"> <img src="figures/message_ablation_diagonal_big.png" alt="Ablation des messages avec diagonales, grandes cartes" width="45%">

*Même ablation pour ExperienceCommunicationDiagonal.*

## Couverture finale par famille de cartes

Tableau : [tables/final_coverage_by_family.md](tables/final_coverage_by_family.md) (moyenne sur les graines, 2 cartes par famille).

## Observations

- **Le contenu des messages ne sert à rien.** Permuter les messages ou les remplacer par une constante ne fait jamais baisser la couverture finale de plus de 0.4 point. Pour ExperienceBasicCommunication en greedy : 97.4 % avec les vrais messages, 97.8 % permutés, 97.5 % constants sur les petites cartes ; 51.2 %, 52.9 % et 52.3 % sur les grandes. Les écarts restent sous un écart-type dans les 16 comparaisons (2 expériences × 2 ablations × 2 jeux de cartes × 2 modes). La politique ne lit pas ce que disent les messages, et l'entraînement du speaker n'apporte rien de mesurable.
- **Le gain vient de la présence des autres drones.** En greedy, la communication fait passer la couverture de 90.8 % à 97.4 % sur les petites cartes et de 39.7 % à 51.2 % sur les grandes, et la version constante garde tout ce gain (97.5 % et 52.3 %). Le canal sert de détecteur de drones à 6 cases par le tunnel, au-delà de la portée des rayons et derrière les virages.
- **Le gain est surtout en greedy.** En stochastique, la communication change peu la couverture : 98.9 → 99.4 % sur les petites cartes, 89.9 → 89.6 % sur les grandes. Le gain greedy porte surtout sur les familles où les drones se gênent : *comb* sur les petites cartes (70.5 → 95.3 %), *bottleneck* (20.5 → 31.9 %), *corner_start_deadend* (47.3 → 64.2 %) et *deceptive* (32.7 → 47.7 %) sur les grandes.
- **Le silence fait pire que l'absence de canal.** Sans aucun signal, la politique tombe sous le modèle entraîné sans communication : 87.1 % contre 90.8 % en greedy sur les petites cartes, 36.3 % contre 39.7 % sur les grandes, et 20.3 % d'épisodes complets au lieu de 39.5 % sur les petites cartes. Un signal nul se lit comme « personne autour », situation qu'elle n'a presque jamais vue en entraînement.
- **Les diagonales ne changent pas la conclusion.** Pour ExperienceCommunicationDiagonal, mêmes résultats : 97.5 % (vrais messages), 97.6 % (permutés), 98.0 % (constants) et 88.9 % (silence) en greedy sur les petites cartes.

## Limites

- Les lignes de référence (vrais messages) viennent des évaluations du 30/11, dont le `--device` et le `--workers` n'ont pas été notés. Les ablations ont tourné sur *cuda* avec 3 workers. Les tirages aléatoires peuvent donc différer, mais pas assez pour changer la conclusion : les ablations permutées et constantes sont à égalité, le silence est loin en dessous.
- Les ablations ont été évaluées avec la version actuelle de `evaluate`, qui n'écrit plus les colonnes « épisodes à 90 % » et « pas pour 90 % » : elles sont vides (—) dans le tableau pour ces conditions.

---

[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [← Précédent : Spécialisation des drones](../specialization/resultats.md)
