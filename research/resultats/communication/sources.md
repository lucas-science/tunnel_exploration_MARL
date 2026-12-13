# Sources

Généré par `python -m synthesize research/resultats/communication` le 2026-12-09 22:39, commit 4faa6c2 (src/ modifié, non commité). Ne pas éditer à la main.

Question : Le contenu des messages appris sert-il, ou seulement la présence des drones qu'ils signalent ?

## Expériences

| Expérience | Libellé | Type | Runs | communication | diagonal_view | message_ablation |
| --- | --- | --- | --- | --- | --- | --- |
| ExperienceClassiqueMLPMixte | Sans communication | rl | 5 | False | False |  |
| ExperienceBasicCommunication | Communication | rl | 5 | True | False |  |
| ExperienceBasicCommunication@shuffle | Communication, messages permutés | rl | 5 | True | False | shuffle |
| ExperienceBasicCommunication@constant | Communication, message constant | rl | 5 | True | False | constant |
| ExperienceBasicCommunication@zero | Communication, silence | rl | 5 | True | False | zero |
| ExperienceCommunicationDiagonal | Communication + diagonales | rl | 5 | True | True |  |
| ExperienceCommunicationDiagonal@shuffle | Communication + diagonales, messages permutés | rl | 5 | True | True | shuffle |
| ExperienceCommunicationDiagonal@constant | Communication + diagonales, message constant | rl | 5 | True | True | constant |
| ExperienceCommunicationDiagonal@zero | Communication + diagonales, silence | rl | 5 | True | True | zero |

Paramètres communs aux expériences RL : hot_vector = False, communication_range = 6, message_noise = 0.1, reward_mode = mixed, reward_alpha = 0.5, n_agents = 4, view_range = 3, max_steps = 500, step_penalty = 0.01, global_state = True, train_maps = small_maps, algorithm = mappo, model = mlp [256, 256], frames = 5120000

## Fichiers lus

| Fichier | Modifié le |
| --- | --- |
| runs/ExperienceBasicCommunication/evaluation/summary.csv | 2026-11-30 14:20 |
| runs/ExperienceBasicCommunication/evaluation_message_constant/summary.csv | 2026-12-09 21:59 |
| runs/ExperienceBasicCommunication/evaluation_message_shuffle/summary.csv | 2026-12-09 21:57 |
| runs/ExperienceBasicCommunication/evaluation_message_zero/summary.csv | 2026-12-09 22:01 |
| runs/ExperienceClassiqueMLPMixte/evaluation/summary.csv | 2026-11-14 21:58 |
| runs/ExperienceCommunicationDiagonal/evaluation/summary.csv | 2026-11-24 20:40 |
| runs/ExperienceCommunicationDiagonal/evaluation_message_constant/summary.csv | 2026-12-09 22:05 |
| runs/ExperienceCommunicationDiagonal/evaluation_message_shuffle/summary.csv | 2026-12-09 22:03 |
| runs/ExperienceCommunicationDiagonal/evaluation_message_zero/summary.csv | 2026-12-09 22:07 |

## Sorties

- figures/message_ablation_small.png
- figures/message_ablation_big.png
- figures/message_ablation_diagonal_small.png
- figures/message_ablation_diagonal_big.png
- tables/overview.md
- tables/overview.csv
- tables/final_coverage_by_family.md
- tables/final_coverage_by_family.csv
