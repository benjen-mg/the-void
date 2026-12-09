"""Build the training labels of the 1.2.0 models that are not in the
CoRE MOF 2024 index:

    python tools/build_ml_labels.py CR.json MOFSimplify/

thevoid_core/data/measured_stability.json.gz
    Measured stabilities, mined from the literature by the Kulik group
    and published with MOFSimplify (MIT licence; MOFSimplify/ is a
    checkout of github.com/hjkgrp/MOFSimplify):
      thermal_C  decomposition temperature from thermogravimetric
                 analysis (model/thermal/ANN/adjusted_TSD_df_all.csv)
      solvent    1 stable on solvent removal, 0 collapses
                 (model/solvent/ANN/dropped_connectivity_dupes/*.csv)
      water      1 stable in water (WS24 classes 3 and 4: high kinetic
                 or thermodynamic stability), 0 not (classes 1 and 2)
                 (model/water_and_acid/features_and_labels.csv)
    Each label is given by CSD refcode there. It is stored here for the
    CoRE MOF 2024 index entries with that refcode (their ASR, FSR and
    ion variants), which is where the descriptors come from. Labels
    whose structure is not in the index are left out: the Void has no
    descriptors for them. "published_test" marks the structures the
    published models were not trained on (their own test split), which
    tools/compare_stability_models.py uses.

thevoid_core/data/coremof2024_water_uptake.json.gz
    Water uptake at 298 K and 1000 Pa (mmol/g), from the Gibbs-ensemble
    isotherm CoRE MOF 2024 gives for each entry (CR.json, CC-BY-4.0;
    UFF4MOF / TIP4P): molecules per simulation supercell, divided by
    the supercell's mass (cells x cell volume x density).
"""

import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "thevoid_core" / "data"
AVOGADRO = 6.02214076e23
PRESSURE_PA = 1000.0


def _rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def measured(folder: Path) -> dict:
    """{refcode: {"thermal_C", "solvent", "water", "published_test": [...]}}."""
    out = {}

    def entry(refcode):
        return out.setdefault(refcode.upper(), {"published_test": []})

    thermal = folder / "model" / "thermal" / "ANN"
    seen = {r["refcode"].upper() for name in ("train.csv", "val.csv") for r in _rows(thermal / name)}
    for r in _rows(thermal / "adjusted_TSD_df_all.csv"):
        e = entry(r["refcode"])
        e["thermal_C"] = round(float(r["T"]), 1)
        if r["refcode"].upper() not in seen:
            e["published_test"].append("thermal_C")
    solvent = folder / "model" / "solvent" / "ANN" / "dropped_connectivity_dupes"
    for part in ("train", "val", "test"):
        for r in _rows(solvent / f"{part}.csv"):
            e = entry(r["refcode"])
            e["solvent"] = 1 if r["flag"] == "1" else 0
            if part == "test":
                e["published_test"].append("solvent")
    water = folder / "model" / "water_and_acid"
    split = {r["MOF_name"].upper(): r["split_0"] for r in _rows(water / "splits" / "water_label.csv")}
    for r in _rows(water / "features_and_labels.csv"):
        e = entry(r["MOF_name"])
        e["water"] = 1 if int(r["water_label"]) >= 3 else 0
        if split.get(r["MOF_name"].upper()) == "test":
            e["published_test"].append("water")
    return out


def water_uptake(record, density):
    """mmol/g at PRESSURE_PA, or None."""
    lines = record.get("GEMC")
    if not isinstance(lines, list) or not density:
        return None
    text = "".join(lines)
    volume = re.search(r"Volume \(cm3\): ([0-9.eE+-]+)", text)
    cells = re.search(r"N of unitcells: ([0-9.]+)", text)
    if not volume or not cells:
        return None
    grams = float(volume.group(1)) * float(cells.group(1)) * float(density)
    for line in lines:
        tokens = line.split()
        if len(tokens) == 3 and tokens[0][:1].isdigit() and float(tokens[0]) == PRESSURE_PA:
            return float(tokens[2]) / AVOGADRO / grams * 1000.0
    return None


def _write(path, payload):
    with gzip.GzipFile(path, "wb", compresslevel=9, mtime=0) as handle:
        handle.write(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB")


def main(argv):
    from thevoid_core.services.reference import coremof

    raw = Path(argv[1]).read_bytes()
    data = json.loads(raw)
    records = {k: r for subset in ("ASR", "FSR", "Ion") for k, r in data[subset].items()}
    labels = measured(Path(argv[2]))
    commit = (Path(argv[2]) / "COMMIT").read_text().strip() if (Path(argv[2]) / "COMMIT").is_file() else ""
    stored, uptake = {}, {}
    for e in coremof.search():
        refcode = (e.values.get("csd_refcode") or "").upper()
        if refcode in labels:
            stored[e.id] = {k: v for k, v in labels[refcode].items() if v != []}
        value = water_uptake(records[e.id], e.values.get("density_g_cm3"))
        if value is not None and value > 0:
            uptake[e.id] = float(f"{value:.5g}")
    counts = {k: sum(1 for v in stored.values() if k in v) for k in ("thermal_C", "solvent", "water")}
    structures = {k: len({(e.values.get("csd_refcode") or "").upper() for e in coremof.search()
                          if e.id in stored and k in stored[e.id]})
                  for k in counts}
    print("measured labels on index entries:", counts, "structures:", structures,
          "of", {k: sum(1 for v in labels.values() if k in v) for k in counts}, "published")
    _write(DATA / "measured_stability.json.gz", {
        "source": {
            "name": "MOFSimplify stability data sets (Kulik group)",
            "url": "https://github.com/hjkgrp/MOFSimplify", "commit": commit,
            "licence": "MIT", "copyright": "Copyright (c) 2023 Kulik Group",
            "citations": [
                "A. Nandy, C. Duan, H. J. Kulik, J. Am. Chem. Soc. 143, 17535 (2021)",
                "A. Nandy, G. Terrones, N. Arunachalam, C. Duan, D. W. Kastner, H. J. Kulik, "
                "Sci. Data 9, 74 (2022)",
                "G. G. Terrones et al., Metal-Organic Framework Stability in Water and Harsh "
                "Environments from Data-Driven Models Trained on the Diverse WS24 Data Set, "
                "J. Am. Chem. Soc. (2024)"],
            "what": "thermal_C: measured decomposition temperature; solvent: 1 stable on "
                    "solvent removal; water: 1 stable in water (WS24 classes 3-4); keyed by "
                    "CoRE MOF 2024 index entry, matched by CSD refcode",
            "index_sha256": hashlib.sha256(raw).hexdigest(),
            "entries": counts, "structures": structures},
        "labels": stored})
    _write(DATA / "coremof2024_water_uptake.json.gz", {
        "source": {"file": "CR.json (CoRE MOF 2024, computation-ready)",
                   "sha256": hashlib.sha256(raw).hexdigest(), "licence": "CC-BY-4.0",
                   "citation": "G. Zhao et al., Matter 8, 102140 (2025)",
                   "what": f"water uptake at 298 K and {PRESSURE_PA:g} Pa, mmol/g, from each "
                           "entry's GEMC isotherm (UFF4MOF / TIP4P)"},
        "uptake_mmol_g": uptake})
    print(len(uptake), "entries with an uptake at", PRESSURE_PA, "Pa")


if __name__ == "__main__":
    main(sys.argv)
