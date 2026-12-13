# Sources

Généré par `python -m synthesize research/resultats/specialization` le 2026-12-09 13:23, commit 18cfeda (src/ modifié, non commité). Ne pas éditer à la main.

Question : L'identifiant fait-il agir les drones différemment dans une même situation, et la récompense mixte change-t-elle cette spécialisation ?

## Expériences

| Expérience | Libellé | Type | Runs | hot_vector | reward_mode |
| --- | --- | --- | --- | --- | --- |
| ExperienceMLPHotVector | MLP + ID, récompense groupée | rl | 5 | True | grouped |
| ExperienceMLPHotVectorMixte | MLP + ID, récompense mixte | rl | 5 | True | mixed |
| ExperienceClassiqueMLP | MLP sans ID, récompense groupée (contrôle) | rl | 5 | False | grouped |
| ExperienceClassiqueMLPMixte | MLP sans ID, récompense mixte (contrôle) | rl | 5 | False | mixed |

Paramètres communs aux expériences RL : diagonal_view = False, communication = False, communication_range = 6, message_noise = 0.1, reward_alpha = 0.5, n_agents = 4, view_range = 3, max_steps = 500, step_penalty = 0.01, global_state = True, train_maps = small_maps, algorithm = mappo, model = mlp [256, 256], frames = 5120000

## Fichiers lus

| Fichier | Modifié le |
| --- | --- |
| runs/ExperienceClassiqueMLP/analyses/policy_probe/specialization.csv | 2026-12-09 13:11 |
| runs/ExperienceClassiqueMLP/analyses/policy_probe/specialization_by_family.csv | 2026-12-09 13:11 |
| runs/ExperienceClassiqueMLPMixte/analyses/policy_probe/specialization.csv | 2026-12-09 13:11 |
| runs/ExperienceClassiqueMLPMixte/analyses/policy_probe/specialization_by_family.csv | 2026-12-09 13:11 |
| runs/ExperienceMLPHotVector/analyses/policy_probe/specialization.csv | 2026-12-09 13:10 |
| runs/ExperienceMLPHotVector/analyses/policy_probe/specialization_by_family.csv | 2026-12-09 13:10 |
| runs/ExperienceMLPHotVectorMixte/analyses/policy_probe/specialization.csv | 2026-12-09 13:11 |
| runs/ExperienceMLPHotVectorMixte/analyses/policy_probe/specialization_by_family.csv | 2026-12-09 13:11 |

## Sorties

- figures/solo/specialization_corridor.png
- figures/solo/specialization_dead_end.png
- figures/solo/specialization_turn.png
- figures/solo/specialization_junction.png
- figures/drones/specialization_corridor_ahead_near.png
- figures/drones/specialization_corridor_ahead_far.png
- figures/drones/specialization_corridor_behind.png
- figures/drones/specialization_turn_in_arm.png
- figures/drones/specialization_turn_behind.png
- figures/drones/specialization_dead_end_behind.png
- figures/drones/specialization_junction_in_branch.png
- figures/drones/specialization_junction_behind.png
- figures/solo/specialization_by_type.png
- figures/drones/specialization_by_type.png
- tables/specialization_summary.md
- tables/specialization_summary.csv
