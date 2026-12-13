import numpy as np
import pytest

from src.synthesis import catalog, data, figures, metrics, spec
from src.synthesis.catalog import CatalogError, Experiment, check_vary
from src.synthesis.data import DataError
from src.synthesis.spec import SpecError, load_spec
from src.tunnel_map import TunnelMap

CORRIDOR_CSV = """\
1,1,6,,
1,1,1,1,1,1,1,1
1,0,0,0,0,0,0,1
1,1,1,1,1,1,1,1
"""
SUMMARY = """\
maps,mode,group,n_runs,n_maps,coverage_mean,coverage_std,solved_rate_mean,solved_rate_std
small_maps,greedy,all,2,1,0.5,0.1,0.2,0.0
small_maps,stochastic,all,2,1,0.8,0.05,0.4,0.1
small_maps,baseline,all,1,1,0.6,,0.1,
"""


def test_ideal_time_is_the_larger_of_share_and_distance(tmp_path):
    path = tmp_path / "corridor.csv"
    path.write_text(CORRIDOR_CSV, encoding="utf-8")
    corridor = TunnelMap.from_csv(path)
    assert metrics.ideal_time(corridor, n_agents=4) == 5
    assert metrics.ideal_time(corridor, n_agents=1) == 6


def test_vary_refuses_a_second_differing_parameter():
    a = Experiment("A", "rl", {"hot_vector": True, "reward_alpha": 0.5})
    b = Experiment("B", "rl", {"hot_vector": False, "reward_alpha": 0.3})
    check_vary([a, b], ["hot_vector", "reward_alpha"])
    with pytest.raises(CatalogError, match="reward_alpha"):
        check_vary([a, b], ["hot_vector"])


@pytest.fixture
def fake_runs(tmp_path, monkeypatch):
    for name in ("ExpA", "ExpB", "Baseline_random"):
        folder = tmp_path / name / "evaluation"
        folder.mkdir(parents=True)
        (folder / "summary.csv").write_text(SUMMARY, encoding="utf-8")
    (tmp_path / "ExpMissing").mkdir()
    params = {"ExpA": {"hot_vector": True}, "ExpB": {"hot_vector": False}, "ExpMissing": {"hot_vector": True}}

    def fake_load(name):
        if name.startswith("Baseline_"):
            return Experiment(name, "baseline", {"algorithm": "random"}, [name])
        return Experiment(name, "rl", params[name], ["seed0", "seed1"])

    for module in (catalog, data):
        monkeypatch.setattr(module, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(spec, "load_experiment", fake_load)
    data.summary.cache_clear()
    yield tmp_path
    data.summary.cache_clear()


def write_spec(folder, text):
    folder.mkdir(exist_ok=True)
    (folder / "synthesis.yaml").write_text(text, encoding="utf-8")
    return folder


def test_missing_summary_points_to_evaluate(fake_runs):
    with pytest.raises(DataError, match="python -m evaluate runs/ExpMissing"):
        metrics.score("ExpMissing", "small_maps", "greedy", "final_coverage")


def test_score_reads_the_summary(fake_runs):
    s = metrics.score("ExpA", "small_maps", "stochastic", "final_coverage")
    assert (s.mean, s.std, s.n_runs) == pytest.approx((80, 5, 2))
    assert np.isnan(metrics.score("Baseline_random", "small_maps", "baseline", "final_coverage").std)


def test_message_ablation_reads_its_own_evaluation(fake_runs):
    folder = fake_runs / "ExpA" / "analyses" / "ablation" / "shuffle"
    folder.mkdir(parents=True)
    (folder / "summary.csv").write_text(SUMMARY.replace("0.8,0.05", "0.7,0.05"), encoding="utf-8")
    assert metrics.score("ExpA@shuffle", "small_maps", "stochastic", "final_coverage").mean == pytest.approx(70)
    with pytest.raises(DataError, match="python -m analyze ablation runs/ExpA"):
        metrics.score("ExpA@zero", "small_maps", "greedy", "final_coverage")


def test_unknown_yaml_key_is_refused(fake_runs, tmp_path):
    folder = write_spec(tmp_path / "s", """
experiments: [ExpA, ExpB]
figures:
  - {name: f, kind: bars, metric: final_coverage, ylmi: [0, 1]}
""")
    with pytest.raises(SpecError, match="ylmi"):
        load_spec(folder)


def test_unknown_metric_is_refused(fake_runs, tmp_path):
    folder = write_spec(tmp_path / "s", """
experiments: [ExpA]
tables: [{name: t, metrics: [coverage]}]
""")
    with pytest.raises(metrics.MetricError, match="coverage"):
        load_spec(folder)


def test_defaults_are_merged_and_overridden(fake_runs, tmp_path):
    folder = write_spec(tmp_path / "s", """
experiments: [ExpA, ExpB]
defaults: {size: [3, 2], legend: {ncol: 2}, tau_max: 4}
figures:
  - {name: f, kind: bars, metric: final_coverage, legend: {show: false}}
""")
    figure = load_spec(folder).figures[0]
    assert figure["size"] == [3, 2]
    assert figure["legend"] == {"ncol": 2, "show": False}
    assert "tau_max" not in figure


def test_ylim_per_map_set_is_applied(fake_runs, tmp_path, monkeypatch):
    folder = write_spec(tmp_path / "s", """
experiments: [ExpA, ExpB]
maps: [small_maps]
baselines: [Baseline_random]
figures:
  - {name: f, kind: bars, metric: final_coverage, ylim: {small_maps: [40, 90]}}
""")
    seen = {}
    monkeypatch.setattr(figures, "save", lambda fig, path: seen.update(ylim=fig.axes[0].get_ylim(), path=path))
    s = load_spec(folder)
    figures.draw(s, s.figures[0], tmp_path)
    assert seen["ylim"] == (40, 90)
    assert seen["path"].name == "f"


def test_specialization_draws_one_image_per_family_and_points_to_analyze(fake_runs, tmp_path, monkeypatch):
    from src.analyses.situations.families import ALL_FAMILIES, PROBE_SCENES
    from src.synthesis.report import write_table
    folder = fake_runs / "ExpA" / "analyses" / "policy_probe"
    folder.mkdir(parents=True)
    lines = ["scene,family,between_drones,between_drones_std"]
    lines += [f"{s},x,{0.6 if s == 'crossroads' else 0.001},0.01" for s in PROBE_SCENES]
    (folder / "specialization.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "specialization_by_family.csv").write_text(
        "family,group,n_scenes,between_drones,between_drones_std\ncorridor,solo,9,0.0,0.0\n"
        "corridor_ahead_near,drones,4,0.05,0.01\n", encoding="utf-8")
    data.specialization.cache_clear()
    data.specialization_families.cache_clear()
    s = load_spec(write_spec(tmp_path / "s", """
experiments: [ExpA, ExpB]
figures: [{name: f, kind: specialization, order: [ExpA]}, {name: g, kind: specialization, by: family, order: [ExpA]}]
tables: [{name: t, kind: specialization}]
"""))
    monkeypatch.setattr(figures, "plot_scene_hbars", lambda *a, **k: None)
    monkeypatch.setattr(figures, "save", lambda fig, path: None)
    from src.analyses.situations.families import group_of
    assert [p.relative_to(tmp_path).as_posix() for p in figures.draw(s, s.figures[0], tmp_path)] == [
        f"{group_of(family)}/f_{family}" for family in ALL_FAMILIES]
    assert [p.relative_to(tmp_path).as_posix() for p in figures.draw(s, s.figures[1], tmp_path)] == ["solo/g", "drones/g"]
    with pytest.raises(DataError, match="python -m analyze policy_probe runs/ExpB"):
        write_table(s, s.tables[0], tmp_path)
    data.specialization.cache_clear()
    data.specialization_families.cache_clear()


def test_mirrors_swap_left_and_right_and_skip_symmetric_scenes():
    from src.analyses.situations.constants import SITUATIONS
    from src.analyses.situations.families import SOLO_SCENES, mirror
    assert SOLO_SCENES["turn_right"] == mirror(SITUATIONS["turn_left"])
    assert "crossroads_mirror" not in SOLO_SCENES and "corridor_mirror" not in SOLO_SCENES


def test_every_scene_has_a_family():
    from src.analyses.situations.constants import SITUATIONS, SITUATIONS_WITH_DRONES
    from src.analyses.situations.families import OTHER, family_of
    assert all(family_of(name) != OTHER for name in [*SITUATIONS, *SITUATIONS_WITH_DRONES])


def test_paired_effects_subtract_per_run():
    import numpy as np
    from src.analyses.ablation import paired_effects

    maps = ["big_maps/test/01_organic.csv", "big_maps/test/02_grid_city.csv"]
    scores = {v: {(run, "greedy"): np.array(values[k]) for k, run in enumerate(["r0", "r1"])}
              for v, values in {"none": [[0.9, 0.8], [0.6, 0.5]], "shuffle": [[0.8, 0.7], [0.5, 0.4]],
                                "zero": [[0.5, 0.5], [0.3, 0.3]]}.items()}
    rows = {(r["group"], r["effect"]): r for r in paired_effects(scores, ["r0", "r1"], maps)}
    assert rows["all", "content"]["mean"] == pytest.approx(0.1)
    assert rows["all", "content"]["std"] == pytest.approx(0.0)
    assert rows["all", "presence"]["mean"] == pytest.approx(0.2)
    assert rows["all", "total"]["ci_low"] < rows["all", "total"]["mean"]


def test_experiments_are_found_in_runs_subfolders(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "RUNS_DIR", tmp_path)
    (tmp_path / "Classiques" / "ExpA" / "seed0").mkdir(parents=True)
    (tmp_path / "Classiques" / "ExpA" / "seed0" / "config.pkl").touch()
    (tmp_path / "Baselines" / "Baseline_random").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    assert catalog.experiment_folders() == {"Baseline_random": tmp_path / "Baselines" / "Baseline_random",
                                            "ExpA": tmp_path / "Classiques" / "ExpA"}
    assert catalog.evaluation_folder("ExpA@zero") == tmp_path / "Classiques" / "ExpA" / "analyses" / "ablation" / "zero"
    (tmp_path / "Other" / "ExpA" / "evaluation").mkdir(parents=True)
    with pytest.raises(CatalogError, match="deux expériences s'appellent ExpA"):
        catalog.experiment_folders()
