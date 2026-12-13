[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [← Précédent : Identifiant et récompense](../id_reward/resultats.md) · [Suivant : Communication apprise →](../communication/resultats.md)

# Spécialisation des drones selon l'identifiant et la récompense

Question : l'identifiant fait-il agir les drones différemment dans une même situation, et la récompense mixte change-t-elle cette spécialisation ?

Mesure : pour chaque scène fixe, on donne la même observation aux 4 drones en ne changeant que l'ID, et on calcule pour chaque seed la variation totale moyenne entre les distributions d'actions des drones, puis on moyenne sur les seeds (Sp, entre 0 et 1, barres d'erreur : écart-type sur les seeds). Pas d'épisode joué, dernier checkpoint de chaque run, 5 seeds par expérience. Chiffres tirés de *tables/specialization_summary.md*, valeurs par scène dans *runs/\<expérience\>/analyses/policy_probe/specialization.csv*.

Scènes : celles de *src/analyses/situations/constants.py* (rangées par type, sans symétriques), plus le symétrique gauche-droite de chaque scène non symétrique, généré à l'analyse et rangé dans le même type : 28 scènes sans autre drone et 42 avec.

Par type, sans puis avec un autre drone :

![Spécialisation par type, sans autre drone](figures/solo/specialization_by_type.png)

![Spécialisation par type, avec un autre drone](figures/drones/specialization_by_type.png)

Une image par type détaille chaque scène : *figures/solo/specialization_\<type\>.png* et *figures/drones/specialization_\<type\>.png*. Les probabilités d'action par drone, pour la première seed, sont dans *runs/\<expérience\>/analyses/policy_probe/action_by_situation/solo/* et *drones/*, une image par type.

![Intersections sans autre drone](figures/solo/specialization_junction.png)

![Virages, l'autre drone dans le virage](figures/drones/specialization_turn_in_arm.png)

Les contrôles sans ID (Sp nulle partout) ne sont que dans la table.

## Vue d'ensemble

| Condition | Sp moyenne, sans drone | Sp max, sans drone | Scènes > 0.01, sans drone | Sp moyenne, avec drones | Sp max, avec drones | Scènes > 0.01, avec drones |
| --- | --- | --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 0.050 | 0.527 | 4 / 28 | 0.055 | 0.465 | 21 / 42 |
| MLP + ID, récompense mixte | 0.078 | 0.632 | 6 / 28 | 0.143 | 0.624 | 22 / 42 |
| MLP sans ID, récompense groupée | 0.000 | 0.000 | 0 / 28 | 0.000 | 0.000 | 0 / 42 |
| MLP sans ID, récompense mixte | 0.000 | 0.000 | 0 / 28 | 0.000 | 0.000 | 0 / 42 |

- **Contrôles sans ID** : Sp est nulle partout, comme attendu, puisque les 4 drones reçoivent exactement la même entrée.
- **La récompense mixte spécialise davantage avec un autre drone en vue** : Sp moyenne 0.143 contre 0.055. Sans autre drone, l'écart est plus petit (0.078 contre 0.050).

## Sans autre drone

| Condition | Couloir (9) | Impasse (3) | Virage (12) | Intersection (4) |
| --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.351 ± 0.055 |
| MLP + ID, récompense mixte | 0.000 ± 0.000 | 0.010 ± 0.004 | 0.000 ± 0.000 | 0.537 ± 0.061 |

- **Seul, un drone ne se spécialise qu'aux intersections**, là où il y a un choix de direction. Dans les couloirs et les virages, tous les drones font exactement la même chose.
- **En récompense groupée, la politique n'est pas symétrique** : Sp vaut 0.527 à la fourche gauche mais 0.016 à la fourche droite. En mixte, les deux fourches sont proches (0.600 et 0.589).

## Avec un autre drone

| Condition | Couloir, drone 1 case devant (4) | Couloir, drone 2-3 cases devant (2) | Couloir, drone derrière (3) | Virage, drone dans le virage (14) | Virage, drone derrière (4) | Impasse, drone derrière (2) | Intersection, drone dans une branche (9) | Intersection, drone derrière (4) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 0.135 ± 0.089 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.042 ± 0.019 | 0.000 ± 0.000 | 0.011 ± 0.012 | 0.064 ± 0.031 | 0.150 ± 0.053 |
| MLP + ID, récompense mixte | 0.120 ± 0.076 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.308 ± 0.106 | 0.000 ± 0.000 | 0.041 ± 0.018 | 0.050 ± 0.036 | 0.171 ± 0.027 |

- **Seul le drone collé compte.** Un drone à 2-3 cases devant, ou derrière dans un couloir ou un virage, donne Sp = 0.000 : les drones agissent comme s'ils étaient seuls. Dans le virage aussi, avec l'autre drone à 2 ou 3 cases, Sp reste sous 0.08.
- **Un drone collé devant, dans un couloir, spécialise autant avec les deux récompenses** (0.135 et 0.120).
- **La récompense mixte se distingue dans les virages, avec le drone juste dans le virage** : 0.308 contre 0.042. En mixte, les 10 scènes où l'autre drone est à 1 case dans le virage sont entre 0.327 et 0.500, à gauche comme à droite. En groupée, elles vont de 0.001 à 0.050 à gauche et de 0.041 à 0.143 à droite.
- **Aux intersections, l'effet dépend de la forme.** Seul, Sp vaut 0.527 / 0.600 à la fourche et 0.350 / 0.327 au carrefour (groupée / mixte). Avec un drone juste derrière, elle tombe à 0.086 / 0.010 à la fourche et 0.059 / 0.003 au carrefour : les drones se mettent à faire la même chose. Au T, elle reste haute (0.455 / 0.624). Avec un drone juste devant au carrefour, Sp vaut 0.465 / 0.430 ; avec un drone dans une branche latérale, elle tombe sous 0.06, et à 0.010 ou moins dans toutes les autres scènes avec un drone dans une branche.

## Limites

- Scènes fixes, vues par un seul drone orienté vers le haut : ça ne dit pas à quelle fréquence ces situations arrivent en épisode.
- *ExperienceClassiqueMLP* utilise les runs réentraînés du 08/12 ; les trois autres expériences sont les runs du 13/11. Tous au dernier checkpoint.

---

[← Recherche](../../README.md) · [Protocole](../../protocole.md) · [← Précédent : Identifiant et récompense](../id_reward/resultats.md) · [Suivant : Communication apprise →](../communication/resultats.md)
