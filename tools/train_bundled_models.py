"""Rebuild thevoid_core/data/models/<name>/ (card.json, model.joblib),
the models bundled with the Void (round 61).

    python tools/train_bundled_models.py [--tune] [name ...]

--tune searches the tree settings again (services/ml/model.py: random
settings compared by cross-validation inside the training rows, nested
for the cross-validated models) and keeps them only where they beat
the default settings on held-out rows; without it the settings stored
in each bundled card are refitted. The measured-label models' cards
also get the comparison with the published models
(bundled.published_comparison). Deterministic for a given scikit-learn
version: the same data, seed and recipe give the same trees.
"""

import sys
import time

from thevoid_core.services.ml import bundled


def _score(model):
    """(the held-out number that decides, higher is better, its name)."""
    m = model.card["test_metrics"]
    if model.kind == "classifier":
        return m["roc_auc"], "ROC AUC"
    return -m["mae"], "MAE"


def _line(name, model, seconds):
    m = model.card["test_metrics"]
    if model.kind == "classifier":
        return (f"{name:18s} held-out n={m['n']} AUC {m['roc_auc']:.3f} accuracy "
                f"{m['accuracy']:.3f} (baseline {m['baseline_accuracy']:.3f}) balanced "
                f"{m['balanced_accuracy']:.3f} Brier {m['brier']:.3f} ({seconds:.0f}s)")
    return (f"{name:18s} held-out n={m['n']} MAE {m['mae']:.3f} (baseline "
            f"{m['baseline_mae']:.3f}) R2 {m['r2']:.3f} rho {m['spearman']:.3f} coverage "
            f"{m['interval_coverage']:.3f} in-domain {m['inside_domain_fraction']:.2f} "
            f"({seconds:.0f}s)")


def main(argv):
    from thevoid_core.services.ml.model import HYPERPARAMETERS

    tune = "--tune" in argv
    names = [a for a in argv[1:] if a != "--tune"] or bundled.bundled_names()
    entries, rows = bundled.training_rows()
    for name in names:
        start = time.time()
        if tune:
            # Tuned settings are kept only where they beat the default
            # on held-out rows: on the small measured sets a search
            # mostly fits noise, and the nested cross-validation shows
            # it. Both numbers go in the card.
            tuned = bundled.train_bundled(name, entries, rows, tune=True)
            default = bundled.train_bundled(name, entries, rows, settings=dict(HYPERPARAMETERS))
            (ts, metric), (ds, _) = _score(tuned), _score(default)
            model = tuned if ts > ds else default
            model.card["recipe"]["tuning_comparison"] = {
                "metric": metric, "default_settings": abs(ds), "tuned_settings": abs(ts),
                "kept": "tuned" if ts > ds else "default",
                "note": "held-out rows; with validation 'cv' the tuned number is nested "
                        "(settings chosen without the held-out fold)"}
            print(f"{name:18s} {metric}: default {abs(ds):.4f}, tuned {abs(ts):.4f} -> "
                  f"{model.card['recipe']['tuning_comparison']['kept']}", flush=True)
        else:
            model = bundled.train_bundled(name, entries, rows)
        if name in bundled.PUBLISHED_COLUMN:
            model.card["comparison"] = bundled.published_comparison(name, entries, rows)
        model.card["training_seconds"] = round(time.time() - start, 1)
        model.save(bundled.MODELS_DIR / name)
        print(_line(name, model, time.time() - start), flush=True)


if __name__ == "__main__":
    main(sys.argv)
