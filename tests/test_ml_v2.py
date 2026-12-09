"""Version 1.2.0: the property models, second version.

Six things changed, and each is checked where it could be silently
wrong:

1. The stability models are trained on measurements (the Kulik group's
   literature data) instead of on another model's predictions. The claim
   that this is better is only true if it holds on structures the
   published model never saw, so the bundled cards carry that
   comparison and the test reads it.
2. A water-uptake model from CoRE MOF 2024's isotherms. Its training
   values were converted from molecules per simulation cell: the check
   is that at low pressure they equal Henry coefficient x pressure,
   which the data file can be asked directly.
3. Descriptors of the linkers' graphs. They are computed from SMILES in
   training and from a structure's bonds at prediction; the two must
   give the same numbers for the same framework, or the model is asked
   about something it was never shown.
4. Tuning must not look at held-out structures (nested cross-validation)
   and must be reproducible.
5. Yes/no models give a probability that means what it says.
6. Explanations must add up to the prediction, and give nothing to
   descriptors the model does not use.
"""

import csv
import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymatgen")
pytest.importorskip("sklearn")

from pymatgen.core import Structure  # noqa: E402

from thevoid_core.services.ml import bundled  # noqa: E402
from thevoid_core.services.ml import descriptors as D  # noqa: E402
from thevoid_core.services.ml import model as M  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
CR_BDC = FIXTURES / "coremof" / "2010[Cr][bpq]3[ASR]1.cif"


def _card(name):
    return json.loads((bundled.MODELS_DIR / name / "card.json").read_text(encoding="utf-8"))


def _graph(smiles):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    return D.linker_graph_counts(
        [a.GetSymbol() for a in molecule.GetAtoms()],
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()])


# ----------------------------------------------------------------------
# 3. Linker graph descriptors
# ----------------------------------------------------------------------


@pytest.mark.parametrize("smiles, expected", [
    # terephthalate: one ring, two carboxylates, 7 bonds end to end
    ("[O-]C(=O)c1ccc(cc1)C(=O)[O-]",
     dict(rings=1, carboxylates=2, donor_groups=2, diameter=7, heavy_atoms=12, ring_atoms=6)),
    # trimesate
    ("[O-]C(=O)c1cc(cc(c1)C(=O)[O-])C(=O)[O-]",
     dict(rings=1, carboxylates=3, donor_groups=3, heavy_atoms=15)),
    # 4,4'-bipyridine: two rings, two pyridyl nitrogens, no carboxylate
    ("c1cnccc1c1ccncc1", dict(rings=2, ring_N=2, carboxylates=0, donor_groups=2, ring_atoms=12)),
    # 2-methylimidazolate: a five-ring with two nitrogens that are not bonded
    ("Cc1ncc[n-]1", dict(rings=1, five_rings=1, ring_N=2, ring_NN_bonds=0, donor_groups=2)),
    # tetrazolate: four ring nitrogens in a row, three N-N bonds
    ("c1nnn[n-]1", dict(five_rings=1, ring_N=4, ring_NN_bonds=3)),
    # 2-aminoterephthalate: the amine is a terminal N, not a donor group
    ("Nc1cc(C(=O)[O-])ccc1C(=O)[O-]", dict(carboxylates=2, terminal_N=1, donor_groups=2)),
    # dobdc: two phenolate oxygens beside two carboxylates
    ("[O-]C(=O)c1cc([O-])c(cc1[O-])C(=O)[O-]", dict(carboxylates=2, terminal_O=2)),
    # a sulfonate
    ("[O-]S(=O)(=O)c1ccc2ccccc2c1", dict(rings=2, oxo_S_P=1, terminal_O=3, carboxylates=0)),
    # a brominated ring
    ("Brc1cc(C(=O)[O-])ccc1C(=O)[O-]", dict(halogens=1, carboxylates=2)),
])
def test_linker_graph_counts_of_linkers_everyone_knows(smiles, expected):
    counts = _graph(smiles)
    assert {k: counts[k] for k in expected} == expected


def test_hydrogens_do_not_change_a_linker_graph():
    """A structure has its hydrogens, a SMILES leaves them out: benzene
    with and without them is the same linker."""
    ring = [(i, (i + 1) % 6) for i in range(6)]
    bare = D.linker_graph_counts(["C"] * 6, ring)
    with_h = D.linker_graph_counts(["C"] * 6 + ["H"] * 6, ring + [(i, i + 6) for i in range(6)])
    assert bare == with_h and bare["rings"] == 1 and bare["heavy_atoms"] == 6
    assert D.linker_graph_counts([], [])["heavy_atoms"] == 0


def test_features_average_the_distinct_linkers():
    bdc = _graph("[O-]C(=O)c1ccc(cc1)C(=O)[O-]")
    bipy = _graph("c1cnccc1c1ccncc1")
    features = D.linker_graph_features([bdc, bipy])
    assert set(features) == set(D.LINKER_GRAPH_FEATURES)
    assert features["linker_carboxylates_mean"] == 1.0
    assert features["linker_carboxylates_max"] == 2.0
    assert features["linker_rings_max"] == 2.0
    assert features["linker_ring_atom_fraction"] == pytest.approx(18 / 24)
    assert all(math.isnan(v) for v in D.linker_graph_features([]).values())


@pytest.mark.parametrize("stem", [
    "2010[Cr][bpq]3[ASR]1", "2017[ZnSi][nan]3[ASR]1", "2019[V][bpq]3[ASR]1",
    "2020[Cd][hcb]2[ASR]1", "2023[Ni][dia]3[ASR]1",
])
def test_a_structure_gets_the_linker_descriptors_it_was_trained_with(stem):
    """The training rows' linker descriptors come from MOFid SMILES, a
    structure's from its bond graph. For the same framework they must be
    equal, feature by feature. (On 200 CoRE SI structures drawn at
    random, all sixteen were equal for 189, and for every one of the
    174 whose linkers agree by composition.)"""
    entries, rows = bundled.training_rows()
    trained = next(row for e, row in zip(entries, rows) if e.id == stem)
    structure = Structure.from_file(FIXTURES / "coremof" / f"{stem}.cif")
    mine = D.linker_graph_features(
        [D.linker_graph_counts(s, e) for s, e in D.organic_linker_graphs(structure)])
    for feature in D.LINKER_GRAPH_FEATURES:
        assert mine[feature] == pytest.approx(trained[feature]), feature
    assert not math.isnan(mine["linker_rings_mean"])


def test_the_new_descriptor_set_contains_the_old_one():
    assert D.COREMOF_V2[:len(D.COREMOF_V1)] == D.COREMOF_V1
    assert set(D.COREMOF_V2) - set(D.COREMOF_V1) == set(D.LINKER_GRAPH_FEATURES)
    row, _notes = D.coremof_descriptors(Structure.from_file(CR_BDC), samples_per_atom=200)
    assert set(D.COREMOF_V2) <= set(row)
    # Cr-BDC: terephthalate.
    assert row["linker_carboxylates_mean"] == 2 and row["linker_rings_mean"] == 1


def test_every_descriptor_belongs_to_a_named_group():
    groups = D.feature_groups(D.COREMOF_V2)
    names = [name for name, _ in groups]
    assert "Other descriptors" not in names and len(names) == 8
    assert sorted(i for _, indices in groups for i in indices) == list(range(len(D.COREMOF_V2)))
    assert D.feature_group("pld_A") == "Pore size and surface"
    assert D.feature_group("metal_Z_max") == "Metal"
    assert D.feature_group("linker_carboxylates_mean") == "Linker binding groups"
    assert D.feature_group("linker_N_fraction") == "Linker elements and functional groups"
    assert D.feature_group("net_pcu") == "Net and interpenetration"
    assert D.feature_group("something_else") == "Other descriptors"


# ----------------------------------------------------------------------
# 1 and 2. The training values
# ----------------------------------------------------------------------


def test_measured_labels_are_what_the_source_says():
    with gzip.open(bundled.MEASURED, "rt", encoding="utf-8") as handle:
        table = json.load(handle)
    source, labels = table["source"], table["labels"]
    assert source["licence"] == "MIT" and "Kulik" in source["copyright"]
    assert source["structures"] == {"thermal_C": 1498, "solvent": 992, "water": 234}
    entries = {e.id: e for e in bundled.training_rows()[0]}
    assert set(labels) <= set(entries)
    for entry_id, values in labels.items():
        assert entries[entry_id].values["csd_refcode"]         # matched by refcode
        assert set(values) <= {"thermal_C", "solvent", "water", "published_test"}
        if "thermal_C" in values:
            assert 50 < values["thermal_C"] < 800
        assert values.get("solvent", 0) in (0, 1) and values.get("water", 0) in (0, 1)
    # ASR and FSR copies of one structure carry one label.
    by_refcode = {}
    for entry_id, values in labels.items():
        by_refcode.setdefault(entries[entry_id].values["csd_refcode"], []).append(
            {k: v for k, v in values.items() if k != "published_test"})
    assert all(all(v == group[0] for v in group) for group in by_refcode.values())


def test_water_uptake_agrees_with_the_henry_coefficient_at_low_loading():
    """The uptakes were converted from molecules per simulation
    supercell to mmol/g. An independent check of that conversion, and
    of the reading that CoRE's first Widom value is water's Henry
    coefficient: where the isotherm is still linear, uptake = KH x P.
    At 1 kPa that holds for the weakly adsorbing half of the
    structures; they agree to a median factor under 2."""
    with gzip.open(bundled.WATER_UPTAKE, "rt", encoding="utf-8") as handle:
        table = json.load(handle)
    uptake = table["uptake_mmol_g"]
    assert table["source"]["licence"] == "CC-BY-4.0" and len(uptake) > 8000
    entries = {e.id: e for e in bundled.training_rows()[0]}
    ratios = []
    for entry_id, value in uptake.items():
        kh = entries[entry_id].values.get("water_kh_mmol_g_pa")
        if kh and value < 0.05:                                # far from saturation
            ratios.append(math.log10(value / (float(kh) * 1000.0)))
    assert len(ratios) > 3000
    assert abs(np.median(ratios)) < math.log10(2)
    assert np.percentile(np.abs(ratios), 75) < math.log10(4)


def test_each_bundled_model_trains_on_what_its_card_says():
    entries, _rows = bundled.training_rows()
    counts = {name: int(np.sum(~np.isnan(bundled.target_values(name, entries))))
              for name in bundled.bundled_names()}
    assert counts["thermal_stability"] == 2580 and counts["solvent_stability"] == 1670
    assert counts["water_stability"] == 399 and counts["water_uptake"] > 8000
    assert set(bundled.bundled_names()) == {
        "thermal_stability", "solvent_stability", "water_stability", "water_kh", "water_uptake"}
    for name in bundled.bundled_names():
        card = _card(name)
        spec = bundled.SPECS[name]
        assert card["kind"] == spec["kind"] and card["recipe"]["validation"] == spec["validation"]
        if spec["source"] == "measured":
            assert card["training_data"]["labels"]["licence"] == "MIT"
            assert card["rows"]["rows"] == counts[name] and card["rows"]["folds"] == 5
        assert card["recipe"]["tuning_comparison"]["kept"] in ("tuned", "default")


def test_measured_models_beat_the_published_ones_on_structures_neither_saw():
    """The reason for retraining. The cards carry the comparison on the
    published models' own test structures (bundled.published_comparison,
    run when the models were built)."""
    thermal = _card("thermal_stability")["comparison"]
    assert thermal["test_structures"] > 250
    assert thermal["this_model"]["mae"] < thermal["published_model"]["mae"] - 3
    assert thermal["this_model"]["mae"] < thermal["baseline_mae"]
    solvent = _card("solvent_stability")["comparison"]
    assert solvent["test_structures"] > 150
    assert solvent["this_model"]["roc_auc"] > solvent["published_model"]["roc_auc"] + 0.03
    # Water: the published values were fitted to their "test" structures,
    # so nothing is claimed, and the card says why.
    water = _card("water_stability")["comparison"]
    assert "not a held-out comparison" in water["published_model_note"]
    assert water["published_model"]["roc_auc"] > 0.97


def test_the_comparison_can_be_recomputed():
    """published_comparison refits on the bundled data; the stored
    numbers are what it gives."""
    stored = _card("solvent_stability")["comparison"]
    again = bundled.published_comparison("solvent_stability")
    assert again["test_rows"] == stored["test_rows"]
    assert again["this_model"]["roc_auc"] == pytest.approx(stored["this_model"]["roc_auc"], abs=0.02)
    assert again["published_model"]["roc_auc"] == pytest.approx(
        stored["published_model"]["roc_auc"])
    with pytest.raises(ValueError, match="not trained on measured"):
        bundled.published_comparison("water_kh")


# ----------------------------------------------------------------------
# 4 and 5. Training: cross-validation, tuning, classifiers
# ----------------------------------------------------------------------


def _synthetic(n=600, seed=0, classify=False):
    """Rows whose target depends on a and b only; c is noise. Three
    rows per group, as CoRE's copies of one structure."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=(3, n))
    signal = 2.0 * a + np.where(b > 0, 1.5, -1.5)
    if classify:
        y = (signal + rng.normal(scale=1.0, size=n) > 0).astype(float)
    else:
        y = signal + rng.normal(scale=0.3, size=n)
    rows = [{"a": a[i], "b": b[i], "c": c[i]} for i in range(n)]
    groups = [f"g{i // 3}" for i in range(n)]
    return rows, y, groups


def _train(rows, y, groups, **options):
    return M.train(rows, y, groups, name="t", label="T", unit="", target="y",
                   descriptor_set="void-v1", features=["a", "b", "c"], **options)


def test_folds_keep_each_group_together_and_cover_every_row():
    groups = [f"g{i // 3}" for i in range(90)]
    folds = M.group_folds(groups, 5, seed=1)
    assert sorted(int(i) for fold in folds for i in fold) == list(range(90))
    for fold in folds:
        inside = {groups[i] for i in fold}
        assert all((groups[i] in inside) == (i in set(fold.tolist())) for i in range(90))
    assert [f.tolist() for f in M.group_folds(groups, 5, seed=1)] == [f.tolist() for f in folds]


def test_cross_validation_scores_every_row_with_a_model_that_did_not_see_it():
    rows, y, groups = _synthetic()
    model = _train(rows, y, groups, validation="cv")
    m = model.card["test_metrics"]
    assert m["n"] == len(y) and model.card["rows"] == {"rows": 600, "groups": 200, "folds": 5}
    assert len(model.estimators) == 5 and model.card["interval"] == "constant"
    assert m["r2"] > 0.9 and m["mae"] < 0.5 * m["baseline_mae"]
    # The held-out errors set the half-width, so about 90% fall inside.
    assert 0.88 <= m["interval_coverage"] <= 0.92
    new_rows, new_y, _ = _synthetic(seed=5)
    p = model.predict_rows(new_rows, explain=False)
    assert all(q.high - q.low == pytest.approx(2 * model.k) for q in p[:20])
    covered = np.mean([q.low <= t <= q.high for q, t in zip(p, new_y)])
    assert 0.85 <= covered <= 0.95


def test_tuning_is_reproducible_and_searches_inside_the_training_rows():
    assert M.candidate_settings(6, seed=0)[0] == M.HYPERPARAMETERS
    assert len(M.candidate_settings(6, seed=0)) == 7
    assert M.candidate_settings(6, seed=0) == M.candidate_settings(6, seed=0)
    rows, y, groups = _synthetic(n=300)
    X = np.array([[r[f] for f in "abc"] for r in rows])
    best, table = M.tune(X, y, groups, "regression", 4, seed=0)
    assert len(table) == 5 and best == min(table, key=lambda row: row[1])[0]
    assert M.tune(X, y, groups, "regression", 4, seed=0)[0] == best
    model = _train(rows, y, groups, validation="cv", tune_settings=3)
    recipe = model.card["recipe"]
    assert recipe["tuned"] and recipe["settings_compared"] == 4 and "nested" in recipe["split"]
    assert len(recipe["hyperparameters"]) == 5               # one choice per fold
    # Refitting with the stored settings, no search: the same model.
    again = _train(rows, y, groups, validation="cv", hyperparameters=recipe["hyperparameters"])
    assert not again.card["recipe"]["tuned"]
    a = [q.value for q in model.predict_rows(rows[:10], explain=False)]
    b = [q.value for q in again.predict_rows(rows[:10], explain=False)]
    assert a == pytest.approx(b)


def test_a_classifier_gives_a_probability_that_means_what_it_says():
    rows, y, groups = _synthetic(n=1500, classify=True)
    model = _train(rows, y, groups, kind="classifier", validation="cv",
                   classes=("unstable", "stable"))
    m = model.card["test_metrics"]
    assert model.kind == "classifier" and model.card["classes"] == ["unstable", "stable"]
    assert m["roc_auc"] > 0.9 and m["accuracy"] > m["baseline_accuracy"] + 0.2
    assert m["brier"] < m["baseline_brier"]
    # Calibration on new data: among predictions near p, about p are 1.
    new_rows, new_y, _ = _synthetic(n=3000, seed=9, classify=True)
    p = np.array([q.value for q in model.predict_rows(new_rows, explain=False)])
    for low, high in ((0.0, 0.2), (0.4, 0.6), (0.8, 1.0)):
        chosen = (p >= low) & (p < high)
        assert chosen.sum() > 100
        assert abs(new_y[chosen].mean() - p[chosen].mean()) < 0.08
    one = model.predict_rows(new_rows[:1])[0]
    assert one.kind == "classifier" and math.isnan(one.low) and math.isnan(one.high)
    assert one.outcome == ("stable" if one.value >= 0.5 else "unstable")
    for row in m["reliability"]:
        assert 0 <= row["observed"] <= 1 and row["n"] > 0


def test_a_classifier_needs_both_outcomes_as_zero_and_one():
    rows, y, groups = _synthetic(n=90)
    with pytest.raises(ValueError, match="both outcomes"):
        _train(rows, y, groups, kind="classifier")
    with pytest.raises(ValueError, match="kind must be"):
        _train(rows, y, groups, kind="ranking")
    with pytest.raises(ValueError, match="validation must be"):
        _train(rows, y, groups, validation="none")


def test_a_classifier_also_trains_with_one_split_and_saves(tmp_path):
    rows, y, groups = _synthetic(n=900, classify=True)
    model = _train(rows, y, groups, kind="classifier")
    assert model.card["rows"]["test"] > 100 and model.card["test_metrics"]["roc_auc"] > 0.85
    loaded = M.Model.load(model.save(tmp_path / "m"))
    a, b = model.predict_rows(rows[:5]), loaded.predict_rows(rows[:5])
    assert [q.value for q in a] == pytest.approx([q.value for q in b])
    assert [q.contributions for q in a] == [q.contributions for q in b]
    assert loaded.kind == "classifier" and loaded.background.shape == (M.BACKGROUND_ROWS, 3)


# ----------------------------------------------------------------------
# 6. Explanations
# ----------------------------------------------------------------------


def test_shapley_values_of_a_function_whose_answer_is_known():
    """f = 3 x0 + x1 x2, groups {x0}, {x1, x2}, {x3}: an additive
    function of the groups, so each group's value is its own term minus
    that term's mean over the background, and the unused group gets 0."""
    rng = np.random.default_rng(0)
    background = rng.normal(size=(16, 4))
    x = np.array([1.0, 2.0, -1.0, 5.0])

    def f(X):
        return 3 * X[:, 0] + X[:, 1] * X[:, 2]

    values, baseline = M._shapley(f, x, background, [[0], [1, 2], [3]])
    assert baseline == pytest.approx(f(background).mean())
    assert values[0] == pytest.approx(3 * (x[0] - background[:, 0].mean()))
    assert values[1] == pytest.approx(x[1] * x[2] - (background[:, 1] * background[:, 2]).mean())
    assert values[2] == pytest.approx(0.0, abs=1e-12)
    assert values.sum() == pytest.approx(f(x[None, :])[0] - baseline)


def test_shapley_shares_an_interaction_between_the_groups_in_it():
    """f = x0 x1 with a background of zeros: neither group does anything
    alone, so each gets half of the product."""
    values, baseline = M._shapley(lambda X: X[:, 0] * X[:, 1], np.array([2.0, 3.0]),
                                  np.zeros((4, 2)), [[0], [1]])
    assert baseline == 0 and values.tolist() == pytest.approx([3.0, 3.0])


def test_a_prediction_is_explained_by_what_the_model_uses():
    rows, y, groups = _synthetic()
    model = _train(rows, y, groups)
    assert [name for name, _ in D.feature_groups(model.features)] == ["Other descriptors"]
    # With one group there is nothing to apportion; give each feature its own.
    wide = M.train(
        [{"lcd_A": r["a"], "metal_Z_max": r["b"], "net_pcu": r["c"]} for r in rows], y, groups,
        name="t", label="T", unit="K", target="y", descriptor_set="void-v1",
        features=["lcd_A", "metal_Z_max", "net_pcu"])
    p = wide.predict_rows([{"lcd_A": 2.0, "metal_Z_max": 1.0, "net_pcu": 0.3}])[0]
    by_group = dict(p.contributions)
    assert set(by_group) == {"Pore size and surface", "Metal", "Net and interpenetration"}
    assert sum(by_group.values()) == pytest.approx(p.value - p.baseline)
    assert p.explanation_scale == "the value"
    assert by_group["Pore size and surface"] > 2.5           # a = 2 above its mean: about +4
    assert by_group["Metal"] > 0.5                           # b > 0: about +1.5
    assert abs(by_group["Net and interpenetration"]) < 0.3   # noise the model ignores
    assert [abs(v) for _, v in p.contributions] == sorted(
        (abs(v) for _, v in p.contributions), reverse=True)
    assert wide.predict_rows([{"lcd_A": 2.0}], explain=False)[0].contributions == []


def test_bundled_models_explain_themselves_and_the_parts_add_up():
    row, _notes = D.coremof_descriptors(Structure.from_file(CR_BDC), samples_per_atom=300)
    for name in bundled.bundled_names():
        model = bundled.load_bundled(name)
        p = model.predict_rows([row])[0]
        assert len(p.contributions) == 8, name
        total = sum(v for _, v in p.contributions)
        if model.transform == "log10":
            assert p.explanation_scale == "log10 of the value"
            assert total == pytest.approx(math.log10(p.value) - p.baseline, abs=1e-6)
        elif model.kind == "classifier":
            assert p.explanation_scale == "probability"
            assert total == pytest.approx(p.value - p.baseline, abs=1e-6)
            assert 0 <= p.baseline <= 1
        else:
            assert total == pytest.approx(p.value - p.baseline, abs=1e-6)


def test_a_model_saved_before_explanations_still_predicts(tmp_path):
    rows, y, groups = _synthetic()
    model = _train(rows, y, groups)
    model.background = None
    loaded = M.Model.load(model.save(tmp_path / "old"))
    p = loaded.predict_rows(rows[:1])[0]
    assert p.contributions == [] and math.isnan(p.baseline) and p.explanation_scale == ""


# ----------------------------------------------------------------------
# Where a person reads it
# ----------------------------------------------------------------------


def test_words_for_predictions_and_contributions():
    from thevoid_core.services.report import (
        describe_prediction,
        explanation_baseline,
        explanation_lines,
        format_contribution,
        interval_text,
    )

    stable = {"kind": "classifier", "value": 0.82, "outcome": "stable", "unit": "",
              "contributions": [["Metal", 0.12], ["Linker binding groups", -0.05]],
              "baseline": 0.6, "explanation_scale": "probability"}
    assert describe_prediction(stable) == "stable (82%)" and interval_text(stable) == "–"
    assert describe_prediction({**stable, "value": 0.2, "outcome": "collapses"}) == "collapses (80%)"
    assert explanation_lines(stable) == ["Metal: +12%", "Linker binding groups: -5%"]
    assert explanation_lines(stable, top=1) == ["Metal: +12%"]
    assert explanation_baseline(stable) == "relative to the model's average, 60%"
    thermal = {"kind": "regression", "value": 411.2, "low": 300.0, "high": 520.0, "unit": "°C"}
    assert describe_prediction(thermal) == "411 °C" and interval_text(thermal) == "300 to 520"
    assert format_contribution(35.4, "the value", "°C") == "+35 °C"
    assert format_contribution(0.5, "log10 of the value") == "×3.16"
    assert format_contribution(-1.0, "log10 of the value") == "÷10"
    assert explanation_lines(thermal) == [] and explanation_baseline(thermal) == ""


def test_the_report_the_summary_and_the_api_carry_outcomes_and_explanations(tmp_path):
    import thevoid
    from thevoid_core.services.report import to_markdown

    fw = thevoid.load(CR_BDC)
    predictions = fw.predict(samples_per_atom=300)
    assert {p.model for p in predictions} == set(bundled.bundled_names())
    solvent = predictions["solvent_stability"]
    assert solvent.kind == "classifier" and solvent.outcome in ("stable", "collapses")
    assert solvent.probability == solvent.value and len(solvent.contributions) == 8
    text = solvent.explain(top=2)
    assert len(text.splitlines()) == 3 and "relative to the model's average" in text
    assert "%" in text.splitlines()[0]
    uptake = predictions["water_uptake"]
    assert uptake.unit == "mmol/g" and uptake.low < uptake.value < uptake.high
    assert ("×" in uptake.explain() or "÷" in uptake.explain())
    assert f"solvent_stability={solvent.outcome} (" in repr(predictions)
    rows = {r["model"]: r for r in predictions.rows()}
    assert rows["solvent_stability"]["outcome"] == solvent.outcome

    report = fw.analyze(pore=False, surface_area=False, topology=False,
                        surface_samples_per_atom=300, predict=["solvent_stability",
                                                               "thermal_stability"])
    stored = report.data["results"]["predictions"]["models"]["solvent_stability"]
    assert stored["outcome"] == solvent.outcome and len(stored["contributions"]) == 8
    markdown = to_markdown(report.data)
    assert "What moved it most" in markdown and f"{solvent.outcome} (" in markdown
    assert "percentage points of probability" in markdown


def test_the_predict_window_shows_outcomes_and_explanations():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from thevoid_core.services.ml.model import Prediction
    from thevoid_core.ui.dialogs.prediction_dialog import PredictionDialog

    QApplication.instance() or QApplication([])
    dialog = PredictionDialog()
    assert dialog.explanation_label.isHidden()
    dialog.set_result({"predictions": [
        Prediction("solvent_stability", "Stable on solvent removal", "", 0.82, math.nan,
                   math.nan, 0.03, True, 1.0, "measured", "classifier", "stable",
                   [["Metal", 0.12], ["Linker binding groups", -0.05], ["Pore size and surface", 0.01]],
                   0.74, "probability"),
        Prediction("thermal_stability", "Thermal decomposition temperature", "°C", 411.2, 300.0,
                   520.0, 10.0, True, 1.0, "measured", "regression", "",
                   [["Metal", 35.0], ["Net and interpenetration", -8.0]], 384.0, "the value"),
    ], "descriptors": {}, "notes": {}})
    row = [dialog.table.item(0, c).text() for c in range(6)]
    assert row[1] == "stable (82%)" and row[2] == "–"
    assert row[5] == "Metal: +12%; Linker binding groups: -5%"          # the two largest
    assert "Pore size and surface: +1%" in dialog.table.item(0, 5).toolTip()
    assert [dialog.table.item(1, c).text() for c in (1, 2, 5)] == [
        "411", "300 – 520", "Metal: +35 °C; Net and interpenetration: -8 °C"]
    dialog.table.selectRow(1)
    shown = dialog.explanation_label.text()
    assert not dialog.explanation_label.isHidden()
    assert "Thermal decomposition temperature" in shown and "384 °C" in shown
    assert "Net and interpenetration: -8 °C" in shown
    assert dialog.explanation_html(7) == ""


def test_the_command_lines_take_the_new_options(tmp_path, capsys):
    from thevoid_core import cli, train_cli

    cli.main([str(CR_BDC), "--out", str(tmp_path / "out"), "-q", "--samples", "300",
              "--no-pore", "--no-surface", "--no-topology", "--predict",
              "solvent_stability,water_uptake"])
    with open(tmp_path / "out" / "summary.csv", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["pred_solvent_stability_outcome"] in ("stable", "collapses")
    assert float(row["pred_water_uptake_low"]) < float(row["pred_water_uptake"])
    assert "pred_water_uptake_outcome" not in row

    assert train_cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "water_uptake:" in out and "ROC AUC" in out and "Brier" in out
    options = train_cli.build_parser().parse_args(
        ["fit", "results", "--target", "t", "--out", "m", "--classify", "--tune", "8",
         "--cross-validate"])
    assert options.classify and options.tune == 8 and options.cross_validate
