# Sources

Généré par `python -m synthesize research/resultats/q1_id_reward` le 2026-12-08 17:48, commit fc21a62 (src/ modifié, non commité). Ne pas éditer à la main.

Question : Sans mémoire ni communication, le RL bat-il l'aléatoire ? Effet de l'identifiant et de la récompense mixte

## Expériences

| Expérience | Libellé | Type | Runs | hot_vector | reward_mode |
| --- | --- | --- | --- | --- | --- |
| ExperienceClassiqueMLP | MLP, récompense groupée | rl | 6 | False | grouped |
| ExperienceMLPHotVector | MLP + ID, récompense groupée | rl | 5 | True | grouped |
| ExperienceClassiqueMLPMixte | MLP, récompense mixte | rl | 5 | False | mixed |
| ExperienceMLPHotVectorMixte | MLP + ID, récompense mixte | rl | 5 | True | mixed |
| Baseline_random | Aléatoire | baseline | 1 |  |  |
| Baseline_random_forward | Aléatoire vers l'avant | baseline | 1 |  |  |
| Baseline_left_hand | Main gauche | baseline | 1 |  |  |
| Baseline_right_hand | Main droite | baseline | 1 |  |  |

Paramètres communs aux expériences RL : diagonal_view = False, communication = False, communication_range = 6, message_noise = 0.1, reward_alpha = 0.5, n_agents = 4, view_range = 3, max_steps = 500, step_penalty = 0.01, global_state = True, train_maps = small_maps, algorithm = mappo, model = mlp [256, 256], frames = 5120000

## Fichiers lus

| Fichier | Modifié le |
| --- | --- |
| runs/Baseline_left_hand/evaluation/coverage_per_map.csv | 2026-11-14 17:59 |
| runs/Baseline_left_hand/evaluation/summary.csv | 2026-11-14 21:58 |
| runs/Baseline_random/evaluation/coverage_per_map.csv | 2026-11-14 17:59 |
| runs/Baseline_random/evaluation/summary.csv | 2026-11-14 21:58 |
| runs/Baseline_random_forward/evaluation/coverage_per_map.csv | 2026-12-04 14:49 |
| runs/Baseline_random_forward/evaluation/summary.csv | 2026-12-04 14:49 |
| runs/Baseline_right_hand/evaluation/coverage_per_map.csv | 2026-11-14 18:00 |
| runs/Baseline_right_hand/evaluation/summary.csv | 2026-11-14 21:58 |
| runs/ExperienceClassiqueMLP/evaluation/coverage_per_map.csv | 2026-11-14 17:20 |
| runs/ExperienceClassiqueMLP/evaluation/summary.csv | 2026-11-14 21:57 |
| runs/ExperienceClassiqueMLPMixte/evaluation/coverage_per_map.csv | 2026-11-14 17:46 |
| runs/ExperienceClassiqueMLPMixte/evaluation/summary.csv | 2026-11-14 21:58 |
| runs/ExperienceMLPHotVector/evaluation/coverage_per_map.csv | 2026-11-14 17:35 |
| runs/ExperienceMLPHotVector/evaluation/summary.csv | 2026-11-14 21:57 |
| runs/ExperienceMLPHotVectorMixte/evaluation/coverage_per_map.csv | 2026-11-14 17:58 |
| runs/ExperienceMLPHotVectorMixte/evaluation/summary.csv | 2026-11-14 21:58 |

## Sorties

- figures/final_coverage_small.png
- figures/final_coverage_big.png
- figures/ablation_id_reward.png
- figures/coverage_normalised_time.png
- tables/overview.md
- tables/overview.csv
- tables/speed.md
- tables/speed.csv
- tables/final_coverage_by_family.md
- tables/final_coverage_by_family.csv

## Avertissements

- nombre de seeds différent : ExperienceClassiqueMLP = 6, ExperienceMLPHotVector = 5, ExperienceClassiqueMLPMixte = 5, ExperienceMLPHotVectorMixte = 5
- baselines : un seul run, sans écart-type
