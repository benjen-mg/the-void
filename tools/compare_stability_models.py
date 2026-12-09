"""Are the models trained on measured stabilities (version 1.2.0) closer
to measurement than the published models whose predictions the Void's
models imitated until then?

    python tools/compare_stability_models.py [old_models_folder] [--write]

The comparison is made where it is fair to both: on the structures of
the published models' own test split (never used to fit them), with the
Void's recipe refitted without those structures
(bundled.published_comparison). old_models_folder: the bundled models
of the Void 1.1 (thevoid_core/data/models at tag v1.1.0), to score the
models that shipped before on the same structures. --write stores the
result in the bundled cards ("comparison").
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from thevoid_core.services.ml import bundled
from thevoid_core.services.ml import descriptors as D
from thevoid_core.services.ml import model as M


def main(argv):
    entries, rows = bundled.training_rows()
    with gzip.open(bundled.MEASURED, "rt", encoding="utf-8") as handle:
        labels = json.load(handle)["labels"]
    results = {}
    for name in bundled.PUBLISHED_COLUMN:
        spec = bundled.SPECS[name]
        c = bundled.published_comparison(name, entries, rows)
        folders = [a for a in argv[1:] if not a.startswith("--")]
        if folders:
            old = M.Model.load(Path(folders[0]) / name)
            y = np.array(bundled.target_values(name, entries), dtype=float)
            test = np.array([spec["target"] in labels.get(e.id, {}).get("published_test", [])
                             for e in entries]) & ~np.isnan(y)
            p = np.array([q.value for q in old.predict_rows(
                [row for row, t in zip(rows, test) if t], explain=False)])
            score = M._classifier_metrics if spec["kind"] == "classifier" else M._metrics
            c["void_1_1_model"] = score(y[test], p)
            c["void_1_1_model"].pop("reliability", None)
        results[name] = c
        print(f"{name}: {c['test_rows']} rows of {c['test_structures']} structures "
              f"(fitted on {c['train_rows']} others)")
        for key in ("published_model", "void_1_1_model", "this_model"):
            if key not in c:
                continue
            m = c[key]
            if spec["kind"] == "classifier":
                print(f"   {key:16s} ROC AUC {m['roc_auc']:.3f}  accuracy {m['accuracy']:.3f}  "
                      f"balanced {m['balanced_accuracy']:.3f}")
            else:
                print(f"   {key:16s} MAE {m['mae']:.1f}  R2 {m['r2']:.3f}  "
                      f"(always the mean: {c['baseline_mae']:.1f})")
        if "published_model_note" in c:
            print("   note:", c["published_model_note"])
    if "--write" in argv:
        # Store the comparison (with the 1.1 models' row, which cannot
        # be recomputed without them) in the bundled cards.
        for name, c in results.items():
            path = bundled.MODELS_DIR / name / "card.json"
            card = json.loads(path.read_text(encoding="utf-8"))
            card["comparison"] = c
            path.write_text(json.dumps(card, indent=1, allow_nan=False), encoding="utf-8")
        print("written to the bundled cards")


if __name__ == "__main__":
    main(sys.argv)
