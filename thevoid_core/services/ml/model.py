"""Property models: an ensemble of gradient-boosted trees on
descriptors, with a calibrated interval or probability, an
applicability domain, and an explanation of each prediction (round 61;
tuning, classifiers, cross-validation and explanations: version 1.2.0).

The training recipe, every choice recorded in the model card:

* Split by structure, not by row. CoRE lists the same framework in its
  ASR and FSR subsets; rows that share a structure (group key) are
  never split across training and held-out rows.
* Two ways to hold rows out (validation=):
  "split", for thousands of structures: 70% train, 10% calibration,
  20% test, seeded. ENSEMBLE_SIZE models, each fitted on a different
  80% subsample of the training rows with its own seed.
  "cv", for the measured data sets of a thousand or so: five folds by
  structure. Each of the five models is fitted on four folds and
  predicts the fifth, so every row is predicted once by a model that
  never saw its structure; the metrics are those predictions'. The
  five models are the ensemble.
* Tuning (tune=N): N random settings of the trees plus the default,
  compared by 3-fold cross-validation by structure inside the training
  rows only. With "cv" this is nested: each fold's settings are chosen
  without its held-out fold, so the reported metrics stay honest.
* The prediction is the ensemble's mean; its spread, sigma, measures
  how much the data pin the answer down.
* Interval (regression). "split": on the calibration rows, the 90th
  percentile of |error| / (sigma + s0) gives a factor k (split
  conformal, normalised by the ensemble spread; s0 is the median sigma)
  and the 90% interval is prediction ± k (sigma + s0); its coverage is
  measured again on the test rows. "cv": the 90th percentile of the
  held-out |error| is the half-width (the same for every structure:
  there are too few rows to learn where the model is surer).
* Probability (classifier). The trees' probability is recalibrated on
  held-out rows with a two-parameter logistic fit (Platt), so that "0.8"
  is right about 8 times in 10; the Brier score and the reliability
  table in the card say how well.
* Applicability domain: descriptors are standardised by the training
  rows. A structure's mean distance to its DOMAIN_K nearest training
  rows is compared with the 95th percentile of that distance among the
  training rows themselves (each left out of its own neighbours). Above
  it, the structure is "outside the domain": an extrapolation.
* Explanation: the Shapley value of each group of descriptors (pore
  geometry, metal, linker chemistry, ...; descriptors.feature_group),
  computed exactly over all combinations of groups against BACKGROUND_ROWS
  training rows. The contributions add up to the prediction minus the
  average prediction over those rows.
* Held-out metrics. Regression: MAE, RMSE, R², Spearman ρ and interval
  coverage, with the MAE of always predicting the training mean.
  Classifier: ROC AUC, accuracy, balanced accuracy and Brier score,
  with the accuracy of always predicting the commoner class.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ENSEMBLE_SIZE = 5
SUBSAMPLE = 0.8
COVERAGE = 0.90
DOMAIN_K = 5
DOMAIN_PERCENTILE = 95
#: Training rows kept for the domain check (a seeded sample of this many;
#: the threshold is measured on the same sample, so the two agree).
DOMAIN_ROWS = 4000
#: 200 trees at 0.1 fit as well as 400 at 0.05 on the CoRE targets
#: (water KH MAE 1.079 vs 1.077 log units) at half the size.
HYPERPARAMETERS = {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31,
                   "min_samples_leaf": 20, "l2_regularization": 0.0}
#: What tuning draws from (tune=N: N random combinations and the default).
SEARCH_SPACE = {"max_iter": (100, 200, 400), "learning_rate": (0.03, 0.06, 0.1),
                "max_leaf_nodes": (7, 15, 31, 63), "min_samples_leaf": (5, 10, 20, 40),
                "l2_regularization": (0.0, 0.1, 1.0, 10.0), "max_features": (0.5, 0.75, 1.0)}
TUNE_FOLDS = 3
CV_FOLDS = 5
#: Training rows an explanation compares a structure with.
BACKGROUND_ROWS = 32
#: Above this many groups of descriptors an explanation is not computed
#: (2**groups combinations).
MAX_EXPLAINED_GROUPS = 12


def _require_sklearn():
    import importlib.util

    if importlib.util.find_spec("sklearn") is None:
        raise ImportError(
            "The property models need scikit-learn, which the Void does not require: "
            "pip install scikit-learn (or pip install -e \".[ml]\")") from None


@dataclass
class Prediction:
    model: str
    label: str
    unit: str
    #: Regression: the value. Classifier: the probability of the
    #: positive outcome (classes[1]).
    value: float
    #: The 90% interval; NaN for a classifier.
    low: float
    high: float
    sigma: float
    in_domain: bool
    domain_distance: float
    note: str = ""
    kind: str = "regression"
    #: Classifier: the likelier outcome, in words.
    outcome: str = ""
    #: [[group of descriptors, contribution], ...], largest first, in
    #: explanation_scale; they add up to (prediction - baseline).
    contributions: list = field(default_factory=list)
    baseline: float = float("nan")
    explanation_scale: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Model:
    name: str
    label: str
    unit: str
    target: str
    #: "log10" when the model works on log10 of the target.
    transform: str
    descriptor_set: str
    features: list
    #: The coremof nets or the batch's nets, for void-v1.
    nets: list = field(default_factory=list)
    estimators: list = field(default_factory=list)
    k: float = 1.0
    s0: float = 0.0
    domain_mean: list = field(default_factory=list)
    domain_scale: list = field(default_factory=list)
    domain_rows: object = None
    domain_threshold: float = math.inf
    card: dict = field(default_factory=dict)
    #: Raw training rows explanations compare with (None: a model saved
    #: before 1.2.0, which gives no explanation).
    background: object = None
    #: The k-d tree of domain_rows, built on first use (not saved).
    _tree: object = field(default=None, repr=False, compare=False)

    @property
    def kind(self) -> str:
        return self.card.get("kind", "regression")

    # -- predicting ---------------------------------------------------

    def _matrix(self, rows):
        return np.array([[row.get(f, np.nan) for f in self.features] for row in rows], dtype=float)

    def _domain(self, X):
        from scipy.spatial import cKDTree

        Z = (X - np.array(self.domain_mean)) / np.array(self.domain_scale)
        Z = np.where(np.isnan(Z), 0.0, Z)  # a missing value sits at the training mean
        if self._tree is None:
            self._tree = cKDTree(self.domain_rows)
        distances, _ = self._tree.query(Z, k=DOMAIN_K)
        return distances.mean(axis=1)

    def _ensemble(self, X):
        """(mean, sigma) in the model's own scale: log10 of the target
        for a log model, the calibrated probability for a classifier."""
        members = _member_predictions(self.estimators, X, self.kind)
        mean, sigma = members.mean(axis=0), members.std(axis=0)
        if self.kind == "classifier":
            mean = _platt(mean, self.card.get("calibration"))
        return mean, sigma

    def explain(self, X_row) -> tuple[list, float]:
        """([[group, Shapley value], ...] largest first, baseline) for
        one row of the feature matrix, in the model's own scale."""
        from thevoid_core.services.ml.descriptors import feature_groups

        if self.background is None or not len(self.background):
            return [], math.nan
        groups = feature_groups(self.features)
        if len(groups) > MAX_EXPLAINED_GROUPS:
            return [], math.nan
        values, baseline = _shapley(lambda M: self._ensemble(M)[0], np.asarray(X_row, float),
                                    np.asarray(self.background, float),
                                    [indices for _name, indices in groups])
        pairs = sorted(([name, float(v)] for (name, _i), v in zip(groups, values)),
                       key=lambda pair: -abs(pair[1]))
        return pairs, float(baseline)

    def predict_rows(self, rows, explain: bool = True) -> list:
        from threadpoolctl import threadpool_limits  # a scikit-learn dependency

        X = self._matrix(rows)
        classifier = self.kind == "classifier"
        scale = ("probability" if classifier else
                 "log10 of the value" if self.transform == "log10" else "the value")
        out = []
        # One OpenMP thread: for a few rows threads only cost, and with
        # the cores busy (a parallel batch) they cost 10x (round 61).
        with threadpool_limits(1, user_api="openmp"):
            mean, sigma = self._ensemble(X)
            half = (np.full(len(rows), math.nan) if classifier else
                    np.full(len(rows), self.k) if self.card.get("interval") == "constant" else
                    self.k * (sigma + self.s0))
            distance = self._domain(X)
            for i in range(len(rows)):
                value, low, high = mean[i], mean[i] - half[i], mean[i] + half[i]
                if self.transform == "log10":
                    value, low, high = 10 ** value, 10 ** low, 10 ** high
                elif self.card.get("clip") and not classifier:
                    lo, hi = self.card["clip"]
                    value, low, high = (float(np.clip(v, lo, hi)) for v in (value, low, high))
                outcome = ""
                if classifier:
                    classes = self.card.get("classes") or ["no", "yes"]
                    outcome = classes[1] if value >= 0.5 else classes[0]
                contributions, baseline = self.explain(X[i]) if explain else ([], math.nan)
                out.append(Prediction(self.name, self.label, self.unit, float(value), float(low),
                                      float(high), float(sigma[i]),
                                      bool(distance[i] <= self.domain_threshold),
                                      float(distance[i]), self.card.get("caveat", ""),
                                      self.kind, outcome, contributions, baseline,
                                      scale if contributions else ""))
        return out

    # -- saving ---------------------------------------------------------

    def save(self, folder) -> Path:
        """card.json (readable) and model.joblib (the fitted trees and
        domain rows)."""
        import joblib
        import sklearn

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        card = dict(self.card)
        card.update({"name": self.name, "label": self.label, "unit": self.unit,
                     "target": self.target, "transform": self.transform,
                     "descriptor_set": self.descriptor_set, "features": list(self.features),
                     "nets": list(self.nets), "k": self.k, "s0": self.s0,
                     "domain_threshold": self.domain_threshold,
                     "sklearn_version": sklearn.__version__})
        (folder / "card.json").write_text(json.dumps(card, indent=1, allow_nan=False),
                                          encoding="utf-8")
        state = {"estimators": self.estimators, "domain_mean": self.domain_mean,
                 "domain_scale": self.domain_scale,
                 "domain_rows": np.asarray(self.domain_rows, dtype=np.float32)}
        if self.background is not None:
            state["background"] = np.asarray(self.background, dtype=float)
        joblib.dump(state, folder / "model.joblib", compress=3)
        return folder

    @classmethod
    def load(cls, folder):
        """A saved model. Only load models you trust: the trees are
        stored with joblib (pickle)."""
        import joblib

        _require_sklearn()
        folder = Path(folder)
        card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        state = joblib.load(folder / "model.joblib")
        return cls(card["name"], card["label"], card["unit"], card["target"], card["transform"],
                   card["descriptor_set"], card["features"], card.get("nets", []),
                   state["estimators"], card["k"], card["s0"], state["domain_mean"],
                   state["domain_scale"], np.asarray(state["domain_rows"], dtype=float),
                   card["domain_threshold"], card, state.get("background"))


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------


def group_split(groups, seed=0, fractions=(0.7, 0.1, 0.2)):
    """(train, calibration, test) row indices, whole groups at a time."""
    rng = np.random.default_rng(seed)
    unique = np.array(sorted(set(groups)))
    rng.shuffle(unique)
    cut1 = int(round(fractions[0] * len(unique)))
    cut2 = int(round((fractions[0] + fractions[1]) * len(unique)))
    which = {g: 0 for g in unique[:cut1]}
    which.update({g: 1 for g in unique[cut1:cut2]})
    which.update({g: 2 for g in unique[cut2:]})
    codes = np.array([which[g] for g in groups])
    return tuple(np.nonzero(codes == c)[0] for c in (0, 1, 2))


def group_folds(groups, n_folds, seed=0):
    """n_folds lists of row indices, whole groups at a time, seeded."""
    rng = np.random.default_rng(seed)
    unique = np.array(sorted(set(groups)))
    rng.shuffle(unique)
    fold_of = {g: i % n_folds for i, g in enumerate(unique)}
    codes = np.array([fold_of[g] for g in groups])
    return [np.nonzero(codes == f)[0] for f in range(n_folds)]


def _metrics(y, p, low=None, high=None):
    from scipy.stats import spearmanr

    residual = p - y
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(residual))),
           "rmse": float(np.sqrt(np.mean(residual ** 2))),
           "r2": float(1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2)) if len(y) > 1 else None,
           "spearman": float(spearmanr(y, p)[0]) if len(y) > 2 else None}
    if low is not None:
        out["interval_coverage"] = float(np.mean((y >= low) & (y <= high)))
    return out


def _classifier_metrics(y, p):
    """y: 0/1; p: probability of 1."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    y = np.asarray(y, dtype=int)
    both = len(set(y.tolist())) == 2
    predicted = (p >= 0.5).astype(int)
    out = {"n": int(len(y)), "positive_fraction": float(y.mean()),
           "roc_auc": float(roc_auc_score(y, p)) if both else None,
           "accuracy": float(np.mean(predicted == y)),
           "balanced_accuracy": float(balanced_accuracy_score(y, predicted)) if both else None,
           "brier": float(np.mean((p - y) ** 2)),
           "baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
           "baseline_brier": float(y.mean() * (1 - y.mean()))}
    table = []
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        chosen = (p >= low) & (p < low + 0.2 + (1e-9 if low == 0.8 else 0.0))
        if chosen.any():
            table.append({"predicted": f"{low:.1f}-{low + 0.2:.1f}", "n": int(chosen.sum()),
                          "mean_predicted": float(p[chosen].mean()),
                          "observed": float(y[chosen].mean())})
    out["reliability"] = table
    return out


def _member_predictions(estimators, X, kind):
    if kind == "classifier":
        return np.array([e.predict_proba(X)[:, 1] for e in estimators])
    return np.array([e.predict(X) for e in estimators])


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _platt(p, calibration):
    """The recalibrated probability: 1 / (1 + exp(-(a logit(p) + b)))."""
    if not calibration:
        return np.asarray(p, dtype=float)
    return 1.0 / (1.0 + np.exp(-(calibration["a"] * _logit(p) + calibration["b"])))


def _fit_platt(p, y):
    from sklearn.linear_model import LogisticRegression

    fit = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), np.asarray(y, dtype=int))
    return {"a": float(fit.coef_[0][0]), "b": float(fit.intercept_[0])}


def _estimator(kind, hyperparameters, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingClassifier if kind == "classifier" else HistGradientBoostingRegressor
    return cls(random_state=seed, **hyperparameters)


def _loss(kind, y, p):
    if kind == "classifier":
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.mean(np.abs(p - y)))


def candidate_settings(n, seed=0) -> list:
    """The default and n random draws from SEARCH_SPACE, without
    repeats."""
    rng = np.random.default_rng(seed)
    out = [dict(HYPERPARAMETERS)]
    keys = sorted(SEARCH_SPACE)
    attempts = 0
    while len(out) < n + 1 and attempts < 50 * (n + 1):
        attempts += 1
        draw = {k: SEARCH_SPACE[k][int(rng.integers(len(SEARCH_SPACE[k])))] for k in keys}
        if draw not in out:
            out.append(draw)
    return out


def tune(X, y, groups, kind, n, seed=0, progress=None, name="") -> tuple[dict, list]:
    """(the best settings, [[settings, loss], ...]) by TUNE_FOLDS-fold
    cross-validation by structure: mean absolute error, or log loss for
    a classifier."""
    folds = group_folds(groups, TUNE_FOLDS, seed + 1000)
    everything = np.arange(len(y))
    table = []
    candidates = candidate_settings(n, seed)
    for c, settings in enumerate(candidates):
        if progress is not None:
            progress(f"{name}: tuning, setting {c + 1} of {len(candidates)}", c, len(candidates))
        losses = []
        for held_out in folds:
            fit_rows = np.setdiff1d(everything, held_out)
            if kind == "classifier" and len(set(y[fit_rows].tolist())) < 2:
                continue
            model = _estimator(kind, settings, seed).fit(X[fit_rows], y[fit_rows])
            losses.append(_loss(kind, y[held_out],
                                _member_predictions([model], X[held_out], kind)[0]))
        table.append([settings, float(np.mean(losses)) if losses else math.inf])
    best = min(table, key=lambda row: row[1])
    return dict(best[0]), table


def _shapley(function, x, background, groups):
    """Exact Shapley values of groups of features for one row x.

    The value of a set of groups is the mean prediction with x's values
    in those groups and each background row's values elsewhere. Returns
    (values per group, the mean prediction over the background); the
    values add up to function(x) - that mean."""
    n = len(groups)
    masks = np.arange(2 ** n)
    rows = np.repeat(background[None, :, :], len(masks), axis=0)
    for g, indices in enumerate(groups):
        chosen = (masks >> g) & 1 == 1
        rows[np.ix_(chosen, range(background.shape[0]), indices)] = x[indices]
    value = function(rows.reshape(-1, background.shape[1])).reshape(len(masks), -1).mean(axis=1)
    size = np.array([bin(m).count("1") for m in masks])
    weight = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                       for k in range(n)])
    out = np.zeros(n)
    for g in range(n):
        without = masks[(masks >> g) & 1 == 0]
        out[g] = np.sum(weight[size[without]] * (value[without | (1 << g)] - value[without]))
    return out, float(value[0])


def train(rows, y, groups, *, name, label, unit, target, descriptor_set, features, nets=(),
          transform="none", seed=0, card=None, progress=None, kind="regression",
          validation="split", tune_settings=0, hyperparameters=None, classes=None) -> Model:
    """Fit a Model on descriptor rows (dicts) and targets y (already
    log10-transformed when transform="log10"; 0/1 for a classifier),
    with the recipe above.

    validation: "split" or "cv". tune_settings: how many random settings
    to compare with the default (0: none). hyperparameters: settings to
    use as they are, a dict or (for "cv") one per fold - how a tuned
    model is refitted without searching again. classes: the two
    outcomes in words, (the 0 outcome, the 1 outcome)."""
    _require_sklearn()
    from scipy.spatial import cKDTree

    if kind not in ("regression", "classifier"):
        raise ValueError(f"kind must be 'regression' or 'classifier', not {kind!r}")
    if validation not in ("split", "cv"):
        raise ValueError(f"validation must be 'split' or 'cv', not {validation!r}")
    X = np.array([[row.get(f, np.nan) for f in features] for row in rows], dtype=float)
    y = np.asarray(y, dtype=float)
    keep = ~np.isnan(y)
    X, y, groups = X[keep], y[keep], [g for g, k in zip(groups, keep) if k]
    if len(y) < 30:
        raise ValueError(f"Only {len(y)} rows with a {target} value: too few to train on")
    if kind == "classifier" and set(np.unique(y).tolist()) != {0.0, 1.0}:
        raise ValueError(f"A classifier needs both outcomes, as 0 and 1; {target} has "
                         f"{sorted(set(np.unique(y).tolist()))[:5]}")
    # Round 67: a feature with no value in any row (open metal sites in a
    # batch run with --no-oms) made scikit-learn's binning fail ("window
    # shape cannot be larger than input array shape"). It carries no
    # information, so it is held at 0 in training; at prediction it is
    # whatever the structure has, and no tree splits on it.
    empty = [f for j, f in enumerate(features) if np.all(np.isnan(X[:, j]))]
    for f in empty:
        X[:, list(features).index(f)] = 0.0
    rng = np.random.default_rng(seed)
    everything = np.arange(len(y))
    group_array = np.array(groups)
    estimators, searches = [], []
    calibration = None
    interval = "normalised"

    def settings_for(fit_rows, member):
        if hyperparameters is not None:
            given = hyperparameters[member] if isinstance(hyperparameters, (list, tuple)) \
                else hyperparameters
            return dict(given)
        if tune_settings:
            best, table = tune(X[fit_rows], y[fit_rows], group_array[fit_rows].tolist(), kind,
                               tune_settings, seed + member, progress, name)
            searches.append(table)
            return best
        return dict(HYPERPARAMETERS)

    if validation == "split":
        train_i, cal_i, test_i = group_split(groups, seed)
        chosen_settings = settings_for(train_i, 0)
        used = [chosen_settings]
        for member in range(ENSEMBLE_SIZE):
            if progress is not None:
                progress(f"{name}: tree ensemble member {member + 1}", member, ENSEMBLE_SIZE)
            chosen = rng.choice(train_i, size=int(SUBSAMPLE * len(train_i)), replace=False)
            estimators.append(_estimator(kind, chosen_settings, seed + member)
                              .fit(X[chosen], y[chosen]))

        def ensemble(indices):
            members = _member_predictions(estimators, X[indices], kind)
            return members.mean(axis=0), members.std(axis=0)

        cal_mean, cal_sigma = ensemble(cal_i)
        test_mean, test_sigma = ensemble(test_i)
        if kind == "classifier":
            calibration = _fit_platt(cal_mean, y[cal_i])
            k, s0 = 1.0, 0.0
            held_y, held_p = y[test_i], _platt(test_mean, calibration)
            metrics = _classifier_metrics(held_y, held_p)
        else:
            s0 = float(np.median(cal_sigma))
            scores = np.abs(cal_mean - y[cal_i]) / (cal_sigma + s0)
            level = min(1.0, math.ceil((len(cal_i) + 1) * COVERAGE) / len(cal_i))
            k = float(np.quantile(scores, level))
            half = k * (test_sigma + s0)
            held_y, held_p = y[test_i], test_mean
            metrics = _metrics(held_y, held_p, test_mean - half, test_mean + half)
            metrics["baseline_mae"] = float(np.mean(np.abs(y[test_i] - y[train_i].mean())))
        fitted_on, held_out = train_i, test_i
        rows_card = {"train": int(len(train_i)), "calibration": int(len(cal_i)),
                     "test": int(len(test_i)), "groups": int(len(set(groups)))}
        validation_text = "70/10/20 by group"
        importance_parts = [(estimators, test_i)]
    else:
        folds = group_folds(groups, CV_FOLDS, seed)
        held_p = np.full(len(y), math.nan)
        used, importance_parts = [], []
        for member, fold in enumerate(folds):
            if progress is not None:
                progress(f"{name}: fold {member + 1} of {CV_FOLDS}", member, CV_FOLDS)
            fit_rows = np.setdiff1d(everything, fold)
            settings = settings_for(fit_rows, member)
            used.append(settings)
            estimator = _estimator(kind, settings, seed + member).fit(X[fit_rows], y[fit_rows])
            estimators.append(estimator)
            held_p[fold] = _member_predictions([estimator], X[fold], kind)[0]
            importance_parts.append(([estimator], fold))
        held_y = y
        if kind == "classifier":
            calibration = _fit_platt(held_p, y)
            k, s0 = 1.0, 0.0
            held_p = _platt(held_p, calibration)
            metrics = _classifier_metrics(y, held_p)
        else:
            interval = "constant"
            level = min(1.0, math.ceil((len(y) + 1) * COVERAGE) / len(y))
            k, s0 = float(np.quantile(np.abs(held_p - y), level)), 0.0
            metrics = _metrics(y, held_p, held_p - k, held_p + k)
            metrics["baseline_mae"] = float(np.mean([
                np.mean(np.abs(y[fold] - y[np.setdiff1d(everything, fold)].mean()))
                for fold in folds]))
        fitted_on, held_out = everything, everything
        rows_card = {"rows": int(len(y)), "groups": int(len(set(groups))), "folds": CV_FOLDS}
        validation_text = (f"{CV_FOLDS}-fold cross-validation by group: every row is predicted "
                           "by a model fitted without its group"
                           + (", settings chosen inside each fold (nested)"
                              if tune_settings and hyperparameters is None else ""))

    mean = np.nanmean(X[fitted_on], axis=0)
    scale = np.nanstd(X[fitted_on], axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    scale = np.where((scale > 0) & ~np.isnan(scale), scale, 1.0)
    Z = np.where(np.isnan((X[fitted_on] - mean) / scale), 0.0, (X[fitted_on] - mean) / scale)
    if len(Z) > DOMAIN_ROWS:
        Z = Z[rng.choice(len(Z), DOMAIN_ROWS, replace=False)]
    Z = Z.astype(np.float32).astype(float)  # stored as float32; threshold measured on the same
    distances, _ = cKDTree(Z).query(Z, k=DOMAIN_K + 1)
    threshold = float(np.percentile(distances[:, 1:].mean(axis=1), DOMAIN_PERCENTILE))
    background = X[rng.choice(fitted_on, size=min(BACKGROUND_ROWS, len(fitted_on)),
                              replace=False)]

    model_card = dict(card or {})
    model_card["kind"] = kind
    model_card["interval"] = interval
    if calibration:
        model_card["calibration"] = calibration
    if kind == "classifier":
        model_card["classes"] = list(classes or ("no", "yes"))
    model = Model(name, label, unit, target, transform, descriptor_set, list(features),
                  list(nets), estimators, k, s0, mean.tolist(), scale.tolist(), Z, threshold,
                  model_card, background)
    held_distance = model._domain(X[held_out])
    inside = held_distance <= threshold
    metrics["inside_domain_fraction"] = float(inside.mean())
    if kind == "regression":
        error = np.abs(held_p - held_y)
        if inside.any():
            metrics["mae_inside_domain"] = float(error[inside].mean())
        if (~inside).any():
            metrics["mae_outside_domain"] = float(error[~inside].mean())
    importances = _importance(importance_parts, X, y, features, seed, kind)
    recipe = {"ensemble_size": len(estimators), "subsample": SUBSAMPLE if validation == "split" else None,
              "hyperparameters": used[0] if validation == "split" else used,
              "validation": validation, "split": validation_text, "seed": seed,
              "tuned": bool(tune_settings and hyperparameters is None),
              "settings_compared": (tune_settings + 1) if tune_settings and hyperparameters is None else 0,
              "interval": ("none: a classifier gives a probability" if kind == "classifier" else
                           f"{int(COVERAGE * 100)}% split conformal, normalised by the ensemble spread"
                           if interval == "normalised" else
                           f"{int(COVERAGE * 100)}% from the held-out errors, one width for all"),
              "probability": ("recalibrated on held-out rows (Platt)" if kind == "classifier"
                              else None),
              "domain": f"mean distance to {DOMAIN_K} nearest training rows (standardised) "
                        f"above their {DOMAIN_PERCENTILE}th percentile",
              "explanation": f"exact Shapley values of descriptor groups against "
                             f"{len(background)} training rows"}
    if searches:
        first = searches[0]
        recipe["default_settings_loss"] = first[0][1]
        recipe["best_settings_loss"] = min(row[1] for row in first)
        recipe["tuning_loss"] = "log loss" if kind == "classifier" else "mean absolute error"
    model.card.update({
        "trained": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "rows": rows_card,
        "recipe": recipe,
        "test_metrics": metrics,
        "features_without_values": empty,
        "metrics_scale": ("probability" if kind == "classifier" else
                          "log10 of the target" if transform == "log10" else "the target"),
        "most_important_features": importances[:8],
    })
    return model


def _importance(parts, X, y, features, seed, kind="regression"):
    """Permutation importance on held-out rows (increase in MAE, or in
    log loss for a classifier), top features first. parts: [(the
    estimators, the rows they did not see), ...]."""
    rng = np.random.default_rng(seed)
    totals = {}
    for estimators, indices in parts:
        M0, target = X[indices], y[indices]

        def loss(M):
            return _loss(kind, target, _member_predictions(estimators, M, kind).mean(axis=0))

        base = loss(M0)
        for j, feature in enumerate(features):
            column = M0[:, j].copy()
            if np.all(np.isnan(column)) or np.nanstd(column) == 0:
                continue
            M = M0.copy()
            M[:, j] = rng.permutation(column)
            totals.setdefault(feature, []).append(loss(M) - base)
    scores = [(feature, round(float(np.mean(v)), 6)) for feature, v in totals.items()]
    return sorted(scores, key=lambda s: -s[1])
