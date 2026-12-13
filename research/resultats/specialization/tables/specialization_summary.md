Sp : variation totale moyenne entre les drones d'une seed, moyennée sur les seeds, puis sur les scènes

| Condition | Seeds | Sp moyenne (sans drone) | Sp max (sans drone) | scènes > 0.01 (sans drone) | Sp moyenne (avec drones) | Sp max (avec drones) | scènes > 0.01 (avec drones) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 5 | 0.050 | 0.527 | 4 / 28 | 0.055 | 0.465 | 21 / 42 |
| MLP + ID, récompense mixte | 5 | 0.078 | 0.632 | 6 / 28 | 0.143 | 0.624 | 22 / 42 |
| MLP sans ID, récompense groupée (contrôle) | 5 | 0.000 | 0.000 | 0 / 28 | 0.000 | 0.000 | 0 / 42 |
| MLP sans ID, récompense mixte (contrôle) | 5 | 0.000 | 0.000 | 0 / 28 | 0.000 | 0.000 | 0 / 42 |

### Par type de scène sans autre drone (nombre de scènes), moyenne ± écart-type sur les seeds

| Condition | Corridor (9) | Dead end (3) | Turn (12) | Junction (4) |
| --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.000 ± 0.000 | 0.351 ± 0.055 |
| MLP + ID, récompense mixte | 0.000 ± 0.000 | 0.010 ± 0.004 | 0.000 ± 0.000 | 0.537 ± 0.061 |
| MLP sans ID, récompense groupée (contrôle) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| MLP sans ID, récompense mixte (contrôle) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

### Par type de scène avec un autre drone (nombre de scènes), moyenne ± écart-type sur les seeds

| Condition | Corridor, drone 1 ahead (4) | Corridor, drone 2-3 ahead (2) | Corridor, drone behind (3) | Turn, drone in the turn (14) | Turn, drone behind (4) | Dead end, drone behind (2) | Junction, drone in a branch (9) | Junction, drone behind (4) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP + ID, récompense groupée | 0.135 ± 0.089 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.042 ± 0.019 | 0.000 ± 0.000 | 0.011 ± 0.012 | 0.064 ± 0.031 | 0.150 ± 0.053 |
| MLP + ID, récompense mixte | 0.120 ± 0.076 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.308 ± 0.106 | 0.000 ± 0.000 | 0.041 ± 0.018 | 0.050 ± 0.036 | 0.171 ± 0.027 |
| MLP sans ID, récompense groupée (contrôle) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| MLP sans ID, récompense mixte (contrôle) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
