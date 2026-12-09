"""The models that ship with the Void (round 61; retrained on measured
stabilities, with better descriptors, tuning and a water-uptake model,
in version 1.2.0). tools/train_bundled_models.py rebuilds them.

What each predicts, and what its training values are:

thermal_stability
    The decomposition temperature (°C), trained on temperatures
    measured by thermogravimetric analysis: the Kulik group's data set
    mined from the literature (MOFSimplify, MIT licence), for the 1,498
    structures of it that are in CoRE MOF 2024.
solvent_stability, water_stability
    Classifiers: the probability that a framework survives solvent
    removal (992 structures), and that it is stable in water (234
    structures; WS24 classes 3-4 against 1-2), from the same source.
    Until 1.2.0 these three were trained on the stabilities CoRE MOF
    2024 lists, which are themselves model predictions. On structures
    the published models never saw, the measured-label models are
    closer to measurement (tools/compare_stability_models.py; the
    numbers are in each model card under "comparison").
water_kh
    The Henry coefficient of water at 298 K (mmol/g/Pa, modelled as
    log10): the first Widom value in CoRE MOF 2024. Simulations
    (UFF4MOF / TIP4P), not predictions. That the value is water's was
    inferred from the data; the isotherms confirm it (uptake at 0.1-10
    Pa is the Henry coefficient times pressure to a median factor 1.5).
water_uptake
    Water uptake at 298 K and 1 kPa (22% of TIP4P's saturation
    pressure), mmol/g, modelled as log10: from CoRE MOF 2024's
    Gibbs-ensemble isotherms. Simulations, with the same force field.

The trees are stored with joblib, tied to the scikit-learn version
that fitted them. With a different version the models are refitted
from the bundled data with the bundled settings (no new search),
deterministically, into the user cache (net.cache_dir()/models), and
the card says so.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from thevoid_core.services.ml import descriptors as D

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MODELS_DIR = DATA_DIR / "models"
LINKERS = DATA_DIR / "coremof2024_linkers.json.gz"
MEASURED = DATA_DIR / "measured_stability.json.gz"
WATER_UPTAKE = DATA_DIR / "coremof2024_water_uptake.json.gz"

_MEASURED_CAVEAT = ("Trained on measurements mined from the literature (MOFSimplify data, Kulik "
                    "group), which carry the scatter of how different groups measure and report "
                    "stability.")

#: source: "index" (a CoRE MOF 2024 index column), "measured" or
#: "water_uptake" (the label files). validation and kind: model.train.
SPECS = {
    "thermal_stability": dict(
        label="Thermal decomposition temperature", unit="°C", target="thermal_C",
        source="measured", transform="none", kind="regression", validation="cv",
        caveat=_MEASURED_CAVEAT + " Decomposition temperatures read from TGA curves differ by "
               "tens of degrees between reports of one material."),
    "solvent_stability": dict(
        label="Stable on solvent removal", unit="", target="solvent", source="measured",
        transform="none", kind="classifier", validation="cv",
        classes=("collapses", "stable"), caveat=_MEASURED_CAVEAT),
    "water_stability": dict(
        label="Stable in water", unit="", target="water", source="measured",
        transform="none", kind="classifier", validation="cv",
        classes=("not stable", "stable"),
        caveat=_MEASURED_CAVEAT + " Only 234 structures: the weakest of the models."),
    "water_kh": dict(
        label="Water Henry coefficient (298 K)", unit="mmol/g/Pa",
        target="water_kh_mmol_g_pa", source="index", transform="log10", kind="regression",
        validation="split",
        caveat="Trained on CoRE MOF 2024's Widom-insertion values (UFF4MOF/TIP4P): "
               "simulations, not measurements."),
    "water_uptake": dict(
        label="Water uptake (298 K, 1 kPa)", unit="mmol/g", target="water_uptake_1kPa_mmol_g",
        source="water_uptake", transform="log10", kind="regression", validation="split",
        caveat="Trained on CoRE MOF 2024's Gibbs-ensemble isotherms (UFF4MOF/TIP4P): "
               "simulations, not measurements. 1 kPa is 22% of the model water's saturation "
               "pressure; CoRE has no value there for about half its entries."),
}

#: Random settings compared with the default when the bundled models
#: are rebuilt with --tune (tools/train_bundled_models.py).
TUNE_SETTINGS = 24


def group_key(entry) -> str:
    """Rows that are the same framework: CoRE's ASR and FSR copies of one
    structure share a refcode apart from the subset tag."""
    refcode = entry.values.get("refcode") or entry.id
    for tag in ("_ASR", "_FSR", "_Ion"):
        refcode = refcode.replace(tag, "")
    return refcode


def training_rows():
    """(entries, descriptor rows) for every CoRE MOF 2024 index entry."""
    from thevoid_core.services.reference import coremof

    with gzip.open(LINKERS, "rt", encoding="utf-8") as handle:
        table = json.load(handle)
    linkers, graphs = table["linkers"], table.get("graphs", {})
    entries = coremof.search()
    rows = [D.coremof_row(e.values, {"fragments": linkers[e.id], "graphs": graphs.get(e.id)}
                          if e.id in linkers else None)
            for e in entries]
    return entries, rows


def target_values(name, entries) -> list:
    """The training value of each index entry for a bundled model (NaN
    where there is none), in the model's scale."""
    spec = SPECS[name]
    if spec["source"] == "index":
        raw = [e.values.get(spec["target"]) for e in entries]
    else:
        path = MEASURED if spec["source"] == "measured" else WATER_UPTAKE
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            table = json.load(handle)
        if spec["source"] == "measured":
            raw = [table["labels"].get(e.id, {}).get(spec["target"]) for e in entries]
        else:
            raw = [table["uptake_mmol_g"].get(e.id) for e in entries]
    values = []
    for v in raw:
        v = float(v) if v not in (None, "") else math.nan
        if spec["transform"] == "log10":
            v = math.log10(v) if v > 0 else math.nan
        values.append(v)
    return values


def label_source(name) -> dict:
    spec = SPECS[name]
    if spec["source"] == "index":
        return {}
    path = MEASURED if spec["source"] == "measured" else WATER_UPTAKE
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return dict(json.load(handle)["source"], file=path.name)


def bundled_settings(name):
    """The tree settings stored with the bundled model, to refit it
    without searching again; None if there is no bundled card yet."""
    card_path = MODELS_DIR / name / "card.json"
    if not card_path.is_file():
        return None
    return json.loads(card_path.read_text(encoding="utf-8")).get("recipe", {}).get(
        "hyperparameters")


def train_bundled(name, entries=None, rows=None, seed=0, progress=None, tune=False,
                  features=None, settings=None):
    """Fit a bundled model from the bundled data. tune: search the tree
    settings (TUNE_SETTINGS random ones); otherwise `settings`, or the
    settings stored with the bundled model, are used as they are."""
    from thevoid_core.services.ml.model import train
    from thevoid_core.services.reference.coremof import index_info

    spec = SPECS[name]
    if entries is None:
        entries, rows = training_rows()
    info = index_info()
    card = {"caveat": spec["caveat"],
            "training_data": {"database": info.get("name"), "citation": info.get("citation"),
                              "doi": info.get("doi"), "licence": info.get("licence"),
                              "index_sha256": info.get("sha256"),
                              "linker_table": LINKERS.name},
            "convention": "descriptors computed as CoRE MOF 2024: Zeo++'s CCDC radii, "
                          "1.655 Å probe (the Void: radii='ccdc')"}
    labels = label_source(name)
    if labels:
        card["training_data"]["labels"] = labels
    if "clip" in spec:
        card["clip"] = list(spec["clip"])
    return train(rows, target_values(name, entries), [group_key(e) for e in entries], name=name,
                 label=spec["label"], unit=spec["unit"], target=spec["target"],
                 descriptor_set="coremof-v2", features=list(features or D.COREMOF_V2),
                 nets=list(D.COREMOF_NETS), transform=spec["transform"], seed=seed, card=card,
                 progress=progress, kind=spec["kind"], validation=spec["validation"],
                 tune_settings=TUNE_SETTINGS if tune else 0,
                 hyperparameters=None if tune else (settings or bundled_settings(name)),
                 classes=spec.get("classes"))


#: The CoRE MOF 2024 index column holding the published model's value
#: for each measured-label model.
PUBLISHED_COLUMN = {"thermal_stability": "stability_thermal_C",
                    "solvent_stability": "stability_solvent",
                    "water_stability": "stability_water"}


def published_comparison(name, entries=None, rows=None, seed=0, settings=None) -> dict:
    """How a measured-label model and the published model whose values
    CoRE MOF 2024 lists (and which the Void's models imitated until
    1.2.0) do on the same measured structures: the published model's
    own test split, which it was not trained on. The Void's recipe is
    refitted here on the remaining labelled structures only, with the
    default tree settings.

    {"test_rows", "test_structures", "train_rows", "this_model": {...},
    "published_model": {...}}; the metrics are model._metrics or
    model._classifier_metrics. For water stability the published values
    reproduce their "test" structures almost perfectly, so they were
    evidently fitted to them: that row is not a held-out comparison,
    and "published_model_note" says so."""
    import numpy as np

    from thevoid_core.services.ml import model as M

    spec = SPECS[name]
    if spec["source"] != "measured":
        raise ValueError(f"{name} is not trained on measured labels")
    if entries is None:
        entries, rows = training_rows()
    with gzip.open(MEASURED, "rt", encoding="utf-8") as handle:
        labels = json.load(handle)["labels"]
    y = np.array(target_values(name, entries), dtype=float)
    has = ~np.isnan(y)
    test = np.array([spec["target"] in labels.get(e.id, {}).get("published_test", [])
                     for e in entries]) & has
    fit = has & ~test
    X = np.array([[row.get(f, np.nan) for f in D.COREMOF_V2] for row in rows], dtype=float)
    if settings is None:
        # The default settings, not the bundled model's tuned ones:
        # those were chosen with every labelled structure in hand, the
        # test structures here among them.
        settings = M.HYPERPARAMETERS
    if isinstance(settings, (list, tuple)):
        settings = list(settings)
    else:
        settings = [settings] * M.CV_FOLDS
    members = [M._estimator(spec["kind"], dict(setting), seed + i).fit(X[fit], y[fit])
               for i, setting in enumerate(settings)]
    ours = M._member_predictions(members, X[test], spec["kind"]).mean(axis=0)
    published = np.array([D._number(e.values.get(PUBLISHED_COLUMN[name])) for e in entries])[test]
    known = ~np.isnan(published)
    score = M._classifier_metrics if spec["kind"] == "classifier" else M._metrics
    out = {"what": "the published model's own test structures, measured labels; this model "
                   "refitted without them",
           "test_rows": int(test.sum()), "train_rows": int(fit.sum()),
           "test_structures": len({group_key(e) for e, t in zip(entries, test) if t}),
           "this_model": score(y[test], ours),
           "published_model": score(y[test][known], published[known])}
    if spec["kind"] == "regression":
        out["baseline_mae"] = float(np.mean(np.abs(y[test] - y[fit].mean())))
    else:
        for key in ("this_model", "published_model"):
            out[key].pop("reliability", None)
        auc = out["published_model"].get("roc_auc")
        if auc is not None and auc > 0.97:
            out["published_model_note"] = (
                f"the published values separate these structures almost perfectly (ROC AUC "
                f"{auc:.3f}), so they were fitted to them: not a held-out comparison")
    return out


_LOADED = {}


def load_bundled(name):
    """The bundled model, retrained into the cache if this
    scikit-learn is not the one that fitted it."""
    import sklearn

    from thevoid_core.services.ml.model import Model

    if name not in SPECS:
        raise ValueError(f"Unknown model {name!r}; bundled: {sorted(SPECS)}")
    if name in _LOADED:
        return _LOADED[name]
    folder = MODELS_DIR / name
    card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
    if card.get("sklearn_version") != sklearn.__version__:
        from thevoid_core.services.reference.net import cache_dir

        cached = cache_dir() / "models" / sklearn.__version__ / name
        if (cached / "card.json").is_file():
            model = Model.load(cached)
        else:
            model = train_bundled(name)
            # What was measured when the bundled trees were built stays
            # with the refitted ones.
            for key in ("comparison",):
                if key in card:
                    model.card[key] = card[key]
            if "tuning_comparison" in card.get("recipe", {}):
                model.card.setdefault("recipe", {})["tuning_comparison"] = \
                    card["recipe"]["tuning_comparison"]
            model.card["retrained_because"] = (
                f"bundled trees were fitted with scikit-learn {card.get('sklearn_version')}, "
                f"this is {sklearn.__version__}")
            model.save(cached)
    else:
        model = Model.load(folder)
    _LOADED[name] = model
    return model


def bundled_names():
    return list(SPECS)
