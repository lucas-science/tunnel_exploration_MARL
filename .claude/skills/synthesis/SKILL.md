---
name: synthesis
description: Workflow for every cross-experiment synthesis in this project (ablations such as ID × reward or reward alpha, coverage comparisons between experiments with different parameters, coverage against steps / T*, result tables for research/resultats or slides). Use whenever the user asks to compare experiments, make an ablation, a comparison figure or a results table from runs/, e.g. "fais l'ablation selon alpha", "compare la couverture de X et Y", "trace la couverture normalisée".
---

# Synthèses inter-expériences

Une synthèse relie plusieurs expériences de `runs/`. Elle est décrite par un fichier `research/resultats/<slug>/synthesis.yaml` et générée par `python -m synthesize`, qui appelle la bibliothèque `src/synthesis/`. On n'écrit pas de script Python jetable.

## Workflow (dans l'ordre)

1. **Inventaire** : `.venv/bin/python -m synthesize --list` liste les expériences réelles, leurs paramètres qui diffèrent, le nombre de seeds et si elles sont évaluées. Ne jamais supposer qu'une expérience existe ou a tel paramètre.
2. **Spécification** : traduire la demande en `synthesis.yaml`. On complète une synthèse existante si elle répond à la même question, sinon on crée `research/resultats/<sujet>/`. Si un choix est ambigu (quelles expériences, quels modes, quelles cartes), montrer le YAML à l'utilisateur avant de générer.
3. **Données manquantes** : si une expérience n'est pas entraînée ou pas évaluée, s'arrêter et donner la commande `train` / `evaluate` exacte. Ne pas la lancer : c'est l'utilisateur qui lance les runs longs, l'un après l'autre.
4. **Génération** : `.venv/bin/python -m synthesize research/resultats/<slug>`. Une erreur (`ylmi` inconnu, `vary` violé, CSV absent) se corrige dans le YAML ou en évaluant, jamais en la contournant.
5. **Texte** : `resultats.md` n'utilise que des chiffres présents dans `tables/` ou `sources.md`. Ne jamais recopier un chiffre de mémoire ni d'une ancienne conversation.
6. **Slides** : copier les PNG de `figures/` dans `research/slides/<deck>/figures/` (skill `beamer-slides`).

## Besoin de code nouveau

| Besoin | Où |
| --- | --- |
| Figure ou métrique réutilisable | nouveau `kind` dans `src/synthesis/figures.py` (`KINDS`, `KIND_KEYS` de `spec.py`) ou nouvelle métrique dans `src/synthesis/metrics.py`, avec un test dans `tests/test_synthesis.py` |
| Figure propre à une seule synthèse | `research/resultats/<slug>/custom.py`, fonction `f(spec, figure, out) -> list[Path]` déclarée par `{name, kind: custom, function: f}`. Elle lit les données via `src.synthesis.metrics` / `data` uniquement. Prévenir l'utilisateur |
| Données qui n'existent pas dans `runs/` (nouveaux épisodes) | pas une synthèse : nouvelle analyse dans `src/analyses/` ou option de `evaluate`, puis la synthèse lit ses sorties |

Le style des figures suit le skill `paper-figures`.

## Format de `synthesis.yaml`

```yaml
question: "Quel alpha pour la récompense mixte ?"
experiments:                       # ou une simple liste de noms
  select: {reward_mode: mixed, hot_vector: true}   # ou names: [{name, label}, ...]
  vary: reward_alpha               # erreur si les expériences diffèrent par autre chose
  labels: {0.3: "α = 0.3"}         # par valeur du facteur ou par nom d'expérience
baselines: [{name: Baseline_left_hand, label: "Main gauche"}]
maps: [small_maps, big_maps]
modes: [greedy, stochastic]
defaults: {size: [3.4, 2.6], legend: {ncol: 3}}    # appliqué à chaque figure, surchargeable
figures:
  - {name: final_coverage, kind: bars, metric: final_coverage, ylim: {small_maps: [60, 100], big_maps: [20, 100]}}
  - {name: ablation_alpha, kind: ablation, metric: final_coverage, maps: big_maps,
     groups: reward_alpha, shade: hot_vector, reference: Baseline_random}
  - {name: coverage_normalised_time, kind: curves, tau_max: 8, marker_at: 1}
tables:
  - {name: overview, metrics: [final_coverage, solved_rate, {coverage_at: 2}, {coverage_auc: 8}]}
  - {name: by_family, metrics: [final_coverage], by: family}
```

- Une expérience `<nom>@<mode>` (`ExperienceBasicCommunication@shuffle`) lit l'analyse d'ablation `runs/<nom>/analyses/ablation/<mode>/` (`python -m analyze ablation runs/<nom>`), avec les paramètres de `<nom>` plus `message_ablation`. La référence est `<nom>@none`, jouée sur les mêmes épisodes que les variantes, pas `<nom>` (l'évaluation).
- Métriques : `final_coverage`, `solved_rate`, `reached_90_rate`, `steps_to_90` (lues dans `summary.csv`), `{coverage_at: k}` et `{coverage_auc: k}` (couverture en temps normalisé pas / T*, depuis `coverage_per_map.csv`).
- Options de toutes les figures : `maps`, `size`, `xlim`, `ylim` (une valeur, ou une par jeu de cartes), `xlabel`, `ylabel`, `legend` (`show`, `ncol`, `top`), `labels` (nom d'expérience → libellé dans la figure), `colors` (mode → couleur).
- `bars` : `metric`, `order`, `baselines` (`true`, `false` ou une liste), `reference`, `width`.
- `ablation` : `metric`, `groups` et `shade` (paramètres d'expérience), `group_labels`, `shade_labels`, `reference`, `width`.
- `curves` : `tau_max`, `marker_at`, `panel_titles` (titre par jeu de cartes, à la place des lettres), `series` (`experiment`, `mode`, `label`, `color`, `linestyle`).
- `specialization` : écart entre drones d'une même seed (variation totale, `runs/<exp>/analyses/policy_probe/specialization.csv`, produit par `python -m analyze policy_probe runs/<exp>`). Barre : moyenne sur les seeds de la TV moyenne entre drones d'une seed, ± écart-type sur les seeds. Par défaut (`by: scene`) une image `<solo|drones>/<name>_<type>` par type de scène (`SITUATION_TYPES` / `DRONE_SITUATION_TYPES` de `src/analyses/situations/constants.py`, symétriques gauche-droite compris), barres horizontales, une par expérience et par scène, scène dessinée à gauche. `by: family` : une barre par type, Sp moyennée sur les scènes du type pour chaque seed puis sur les seeds, images `solo/<name>` et `drones/<name>`. Options `order`, `width`, `by`.
- Table `{name, kind: specialization, threshold}` : par expérience, Sp moyenne et max, nombre de scènes au-dessus du seuil, sans puis avec autre drone, puis Sp par type de scène, sans puis avec autre drone.
- Une clé inconnue est une erreur qui liste les clés possibles.

## Nommage

| Élément | Règle |
| --- | --- |
| Dossier | `research/resultats/<sujet>/` en snake_case, sans préfixe de question, par ex. `id_reward`, `reward_alpha`, `specialization` |
| Figure | `name` du YAML. Suffixe `_small` / `_big` ajouté si la figure couvre plusieurs jeux de cartes |
| Table | `tables/<name>.md` (lecture) et `.csv` (format long : experiment, maps, mode, metric, mean, std, n_runs) |
| Expérience | `--experiment Experience<Archi><Options>`, une seule variation par nom (`ExperienceMLPHotVectorMixteAlpha03`) |
| Scripts d'exploration | uniquement dans le scratchpad, jamais dans le repo |

`figures/`, `tables/` et `sources.md` sont générés : ne pas les éditer à la main.

## Modèle de demande (pour l'utilisateur)

> Synthèse : *question* · expériences (liste ou filtre + facteur qui varie) · métriques · cartes (*small*, *big*) · modes · sorties (figure, table, slide)
