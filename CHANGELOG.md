# Changes

What changed in each published version of the Void, newest first. Every
version is on the [releases page](https://github.com/benjen-mg/the-void/releases),
with the Windows installer, and on Zenodo (doi:10.5281/zenodo.23578711).

Version numbers: the third number changes for a fix, the second when
something new is added, the first if results or the Python API change
in a way that could break existing work.

## 1.2.0 (10 December 2026)

**The property models, rebuilt.** Analysis > Predict Properties,
`the-void-analyze --predict` and `fw.predict()`.

- **Stability models trained on measurements.** The thermal, solvent-removal
  and water stability models are now trained on measured values from the
  literature (the Kulik group's MOFSimplify data), not on another model's
  predictions. On structures neither had seen, the thermal model's error
  against measurement fell from 53 °C to 44 °C, and the solvent model's
  ROC AUC rose from 0.72 to 0.79. The water model has only 234 structures
  behind it and is the weakest (ROC AUC 0.73); no fair comparison with the
  old one is possible, and the README says why.
- **Yes or no, with a probability.** Solvent and water stability now answer
  "stable (82%)" and the like; the probability is calibrated on held-out
  structures. In the summary CSV, `pred_<model>` is that probability,
  `pred_<model>_outcome` the answer, and the `_low`/`_high` columns are
  empty for these two models.
- **New model: water uptake** at 298 K and 1 kPa, from CoRE MOF 2024's
  simulated isotherms.
- **What moved each prediction.** Every prediction lists how much each
  group of descriptors (pore size, metal, linker binding groups, the
  net, ...) pushed it up or down. In the Predict window, select a row to
  see all of them; in Python, `prediction.explain()`.
- **Better descriptors.** The models now see what the linkers are built
  from (rings, carboxylates, azole nitrogens, functional groups, length).
  The water Henry coefficient model improved from R² 0.73 to 0.76.
- **Tuned settings**, kept only where they did better on held-out
  structures (three models of five).
- `the-void-train fit` gained `--tune N`, `--cross-validate` and
  `--classify`; `thevoid.train` the same options.

Things that changed and may affect existing scripts: predictions from
1.1 and 1.2 differ; the bundled models' descriptor set is now called
`coremof-v2` (the key under `predictions.descriptors`); and the
solvent and water stability models no longer give an interval.

There is still no CO2, CH4 or H2 uptake model: no open database of those
simulations could be reached when this version was built.

## 1.1.1 (19 November 2026)

**New licence: PolyForm Noncommercial 1.0.0**, replacing CC BY-NC-ND 4.0,
from this version on. Nothing else changed from 1.1.0. The Void stays free
for research, teaching and other non-commercial use, and commercial use
still needs permission. What changes: the licence is written for software,
includes a patent licence, says plainly that universities and public
research organisations may use it however they are funded, and allows
sharing modified versions for non-commercial purposes. Versions 1.0.0 to
1.1.0 stay under CC BY-NC-ND 4.0.

## 1.1.0 (15 November 2026)

**New: SHELX files and refinement details.** For people who solve and
refine structures in Olex2 or SHELXL and want to look at the framework
before a CIF exists.

- Opens SHELX `.res` and `.ins` files: File > Open, drag and drop,
  `the-void-analyze` and `thevoid.load`. Free variables, special
  positions, `PART` disorder, residues and riding hydrogens are read, so
  occupancies and cell contents are those of the refinement.
- Shows what a file reports about its refinement, from a SHELXL `.res`
  or from a CIF: R1, wR2, goodness of fit, data / restraints /
  parameters, the largest difference peak and hole, temperature and
  wavelength, and whether a solvent mask or twinning was used. It is in
  a Refinement box on the Structure tab, in the JSON and Markdown
  reports, and is `Framework.refinement` in Python.
- Checked against SHELXL: a `.res` and the CIF SHELXL wrote from the same
  refinement give the same sites, occupancies, disorder groups and
  refinement numbers.

The Void reads these files. It does not refine structures, and it does
not yet draw displacement ellipsoids.

## 1.0.1 (28 October 2026)

Not released on its own; included in 1.1.0.

- **Fixed:** every CIF the Void writes now has unique atom labels
  (Zn1, Zn2, ... C1, C2, ...), as the CIF standard requires. Before, the
  symmetry copies of an atom all kept the label of the atom they came
  from, and Olex2, SHELX and other programs rejected or renamed them.
  This applies to File > Export CIF, `Framework.write_cif`, batch CIFs
  and functionalised variants.

## 1.0.0 (21 October 2026)

The first public version: the desktop application, the command-line
tools and the `thevoid` Python package, with a Windows installer.
The [README](README.md) describes everything in it.
