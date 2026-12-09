"""Descriptors for the property models (round 61, roadmap 4a).

A model is only as good as the agreement between the numbers it was
trained on and the numbers it is given. So each descriptor set is
defined twice, once from the training data and once from a structure
the Void analyses, and the two are checked to agree
(tests/test_ml.py).

"coremof-v1": the CoRE MOF 2024 models.
    Training: the bundled CoRE MOF 2024 index (Zeo++ geometry, CCDC
    radii, 1.655 Å probe) and the linker chemistry of CoRE's MOFid
    strings (data/coremof2024_linkers.json.gz).
    A structure: the Void's geometry computed the same way (the CoRE
    comparison's convention: radii="ccdc", probe 1.655 Å), which agrees
    with CoRE's to a median 0.03 Å (PLD) and about 1% (ASA) on 76
    structures (rounds 56-58). Its linker chemistry comes from the
    organic fragments of the bond graph (organic_fragments).
"coremof-v2" (version 1.2.0): coremof-v1 and LINKER_GRAPH_FEATURES, what
    the linkers are built from (rings, carboxylates, azole nitrogens,
    functional groups, length), read from the heavy-atom graph alone.
    Training: the graphs of CoRE's MOFid SMILES. A structure: the bond
    graph of each organic fragment. Both go through linker_graph_counts.
"void-v1": models trained on a the-void-analyze batch (the-void-train).
    Both sides are the same summary-CSV columns plus composition
    features parsed from its formula, so training and prediction go
    through the same code.
"""

from __future__ import annotations

import math

#: Heteroatoms whose share of a linker's heavy atoms is a descriptor.
LINKER_ELEMENTS = ("N", "O", "F", "Cl", "Br", "S", "P")

#: The 15 most common single-node nets of CoRE MOF 2024 (counted over the
#: whole index), in order; any other net is "other", and a net that
#: CrystalNets (CoRE) or the Void calls unstable is "unstable".
COREMOF_NETS = ("pcu", "dia", "sql", "pts", "hcb", "rtl", "bpq", "srs", "flu", "kgd",
                "nbo", "ths", "tbo", "sod", "bcu")

COREMOF_V1 = (
    "lcd_A", "pld_A", "asa_m2_g", "nasa_m2_g", "density_g_cm3", "mean_atomic_mass",
    "dimension", "catenation", "has_oms",
    "n_metal_species", "metal_Z_max", "metal_Z_min", "metal_electronegativity_mean",
    "metal_row_max", "metal_group_max", "has_lanthanide", "has_alkali_or_alkaline_earth",
    *(f"linker_{e}_fraction" for e in LINKER_ELEMENTS),
    "linker_types", "linker_heavy_atoms_max",
    *(f"net_{n}" for n in COREMOF_NETS), "net_other", "net_unstable",
)

VOID_V1_BASE = (
    "lcd_A", "pld_A", "void_fraction_percent", "channel_asa_m2_per_g", "density_g_cm3",
    "accessible_dimensionality", "has_oms", "mean_atomic_mass",
    "n_metal_species", "metal_Z_max", "metal_Z_min", "metal_electronegativity_mean",
    "metal_row_max", "metal_group_max", "has_lanthanide", "has_alkali_or_alkaline_earth",
    *(f"{e}_fraction" for e in LINKER_ELEMENTS),
)

NAN = float("nan")


def oms_checkable(metals) -> bool:
    """Whether the Void's open-metal-site detection checks every metal
    here (oms_detection.OMS_SUPPORTED_METALS: 16 metals until round 69,
    which added the lanthanides with Y, Th-Pu, In and Ag, calibrated on
    CoRE's labels). For a structure with any other (alkali metals, Pb,
    Bi, ...) it cannot say "no open metal sites", so has_oms is missing
    on both sides, training and prediction. Round 61 found this:
    reporting 0 there had moved predicted water Henry coefficients of
    Ce, Sm, Eu, Gd and U MOFs by 9-11 decades."""
    from thevoid_core.services.oms_detection import OMS_SUPPORTED_METALS

    return all(m in OMS_SUPPORTED_METALS for m in metals)


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NAN
    return number if math.isfinite(number) else NAN


def metal_features(metals) -> dict:
    """Features of the set of metals (and CoRE's metalloids)."""
    from pymatgen.core import Element

    elements = []
    for symbol in metals:
        try:
            elements.append(Element(symbol))
        except (ValueError, KeyError):
            continue
    if not elements:
        return {"n_metal_species": 0.0, "metal_Z_max": NAN, "metal_Z_min": NAN,
                "metal_electronegativity_mean": NAN, "metal_row_max": NAN,
                "metal_group_max": NAN, "has_lanthanide": 0.0,
                "has_alkali_or_alkaline_earth": 0.0}
    negativities = [e.X for e in elements if e.X == e.X]
    return {
        "n_metal_species": float(len(elements)),
        "metal_Z_max": float(max(e.Z for e in elements)),
        "metal_Z_min": float(min(e.Z for e in elements)),
        "metal_electronegativity_mean": (sum(negativities) / len(negativities)
                                         if negativities else NAN),
        "metal_row_max": float(max(e.row for e in elements)),
        "metal_group_max": float(max(e.group for e in elements)),
        "has_lanthanide": float(any(e.is_lanthanoid or e.is_actinoid for e in elements)),
        "has_alkali_or_alkaline_earth": float(any(e.is_alkali or e.is_alkaline
                                                  for e in elements)),
    }


def linker_features(fragments) -> dict:
    """fragments: element-count dicts, one per distinct linker. Shares
    of heavy atoms, averaged over the distinct linkers (each linker
    type once, as MOFid lists them)."""
    names = [f"linker_{e}_fraction" for e in LINKER_ELEMENTS]
    rows = []
    for counts in fragments:
        heavy = sum(v for k, v in counts.items() if k not in ("H", "D", "T"))
        if heavy and counts.get("C"):
            rows.append(([counts.get(e, 0) / heavy for e in LINKER_ELEMENTS], heavy))
    if not rows:
        return {**{n: NAN for n in names}, "linker_types": 0.0, "linker_heavy_atoms_max": NAN}
    out = {n: sum(r[0][i] for r in rows) / len(rows) for i, n in enumerate(names)}
    out["linker_types"] = float(len(rows))
    out["linker_heavy_atoms_max"] = float(max(r[1] for r in rows))
    return out


#: What a linker's heavy-atom graph is described by (coremof-v2). No
#: bond orders or hydrogens are used: a structure from diffraction has
#: neither reliably, and MOFid's SMILES and the Void's bond graph agree
#: on which heavy atoms are joined.
LINKER_GRAPH_COUNTS = ("rings", "five_rings", "carboxylates", "ring_N", "ring_NN_bonds",
                       "terminal_N", "terminal_O", "halogens", "oxo_S_P", "donor_groups",
                       "diameter")
#: Per-structure features made from them: the mean over the distinct
#: linkers of each, the largest of four, and the share of ring atoms.
LINKER_GRAPH_FEATURES = (
    *(f"linker_{name}_mean" for name in LINKER_GRAPH_COUNTS),
    "linker_rings_max", "linker_carboxylates_max", "linker_donor_groups_max",
    "linker_diameter_max", "linker_ring_atom_fraction",
)

#: coremof-v2 (version 1.2.0): coremof-v1 and the linkers' graphs.
COREMOF_V2 = (*COREMOF_V1, *LINKER_GRAPH_FEATURES)
#: The order linker graph counts are stored in (data/coremof2024_linkers).
LINKER_GRAPH_STORED = (*LINKER_GRAPH_COUNTS, "heavy_atoms", "ring_atoms")

HALOGENS = ("F", "Cl", "Br", "I")


def linker_graph_counts(symbols, edges) -> dict:
    """LINKER_GRAPH_COUNTS (and ring_atoms, heavy_atoms) of one linker:
    symbols of its atoms and the (i, j) pairs that are bonded. Hydrogens
    are dropped first.

    rings          independent rings (bonds - atoms + 1: benzene 1,
                   naphthalene 2, biphenyl 2)
    five_rings     five-membered rings among a smallest set of rings
    carboxylates   carbons carrying two oxygens that are bonded to
                   nothing else in the linker
    ring_N         nitrogens in a ring (pyridyl, azolate)
    ring_NN_bonds  N-N bonds in a ring (pyrazolate 1, 1,2,4-triazolate
                   1, tetrazolate 3)
    terminal_N     nitrogens with one neighbour (amine, nitrile)
    terminal_O     oxygens with one neighbour outside a carboxylate
                   (hydroxy, phenolate, carbonyl, N-oxide, nitro)
    halogens       F, Cl, Br, I
    oxo_S_P        S or P carrying two or more such oxygens (sulfonate,
                   phosphonate)
    donor_groups   carboxylates + ring N with two neighbours + oxo_S_P:
                   roughly, the points a linker binds metals with
    diameter       bonds along the longest shortest path: its length
    """
    import networkx as nx

    keep = [i for i, s in enumerate(symbols) if s not in ("H", "D", "T")]
    index = {old: new for new, old in enumerate(keep)}
    heavy = [symbols[i] for i in keep]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(heavy)))
    graph.add_edges_from((index[a], index[b]) for a, b in edges
                         if a in index and b in index and a != b)
    out = dict.fromkeys(LINKER_GRAPH_COUNTS, 0.0)
    out["heavy_atoms"] = float(len(heavy))
    out["ring_atoms"] = 0.0
    if not heavy:
        return out
    parts = nx.number_connected_components(graph)
    out["rings"] = float(graph.number_of_edges() - len(heavy) + parts)
    in_ring = set()
    if out["rings"]:
        cycles = nx.minimum_cycle_basis(graph)
        out["five_rings"] = float(sum(1 for c in cycles if len(c) == 5))
        for cycle in cycles:
            in_ring.update(cycle)
    out["ring_atoms"] = float(len(in_ring))
    degree = dict(graph.degree())
    carboxylate_oxygens = set()
    for i, symbol in enumerate(heavy):
        if symbol != "C":
            continue
        oxygens = [j for j in graph[i] if heavy[j] == "O" and degree[j] == 1]
        if len(oxygens) >= 2:
            out["carboxylates"] += 1
            carboxylate_oxygens.update(oxygens)
    two_coordinate_ring_n = 0
    for i, symbol in enumerate(heavy):
        if symbol == "N":
            if i in in_ring:
                out["ring_N"] += 1
                two_coordinate_ring_n += degree[i] == 2
            elif degree[i] == 1:
                out["terminal_N"] += 1
        elif symbol == "O":
            if degree[i] == 1 and i not in carboxylate_oxygens:
                out["terminal_O"] += 1
        elif symbol in HALOGENS:
            out["halogens"] += 1
        elif symbol in ("S", "P"):
            if sum(1 for j in graph[i] if heavy[j] == "O" and degree[j] == 1) >= 2:
                out["oxo_S_P"] += 1
    out["ring_NN_bonds"] = float(sum(1 for a, b in graph.edges
                                     if heavy[a] == "N" and heavy[b] == "N"
                                     and a in in_ring and b in in_ring))
    out["donor_groups"] = out["carboxylates"] + two_coordinate_ring_n + out["oxo_S_P"]
    largest = max(nx.connected_components(graph), key=len)
    out["diameter"] = float(nx.diameter(graph.subgraph(largest))) if len(largest) > 1 else 0.0
    return out


def linker_graph_features(counts_per_linker) -> dict:
    """LINKER_GRAPH_FEATURES from the linker_graph_counts of each
    distinct linker; all missing when there is none."""
    rows = [c for c in counts_per_linker if c and c.get("heavy_atoms")]
    if not rows:
        return dict.fromkeys(LINKER_GRAPH_FEATURES, NAN)
    out = {f"linker_{name}_mean": sum(r[name] for r in rows) / len(rows)
           for name in LINKER_GRAPH_COUNTS}
    for name in ("rings", "carboxylates", "donor_groups", "diameter"):
        out[f"linker_{name}_max"] = max(r[name] for r in rows)
    out["linker_ring_atom_fraction"] = (sum(r["ring_atoms"] for r in rows)
                                        / sum(r["heavy_atoms"] for r in rows))
    return out


#: Groups of descriptors a prediction is explained by, in the order
#: shown. A descriptor belongs to the first group whose test it passes.
FEATURE_GROUPS = (
    ("Pore size and surface", lambda f: f in (
        "lcd_A", "pld_A", "asa_m2_g", "nasa_m2_g", "void_fraction_percent",
        "channel_asa_m2_per_g", "accessible_dimensionality")),
    ("Density and atomic mass", lambda f: f in ("density_g_cm3", "mean_atomic_mass")),
    ("Open metal sites", lambda f: f == "has_oms"),
    ("Metal", lambda f: f.startswith(("metal_", "n_metal")) or f in (
        "has_lanthanide", "has_alkali_or_alkaline_earth")),
    ("Linker binding groups", lambda f: f.startswith("linker_") and any(
        key in f for key in ("carboxylates", "ring_N", "donor_groups", "oxo_S_P"))),
    ("Linker size and rings", lambda f: f.startswith("linker_") and any(
        key in f for key in ("rings", "diameter", "ring_atom", "heavy_atoms", "linker_types"))),
    ("Linker elements and functional groups", lambda f: f.startswith("linker_")
     or f.endswith("_fraction")),
    ("Net and interpenetration", lambda f: f.startswith("net_") or f in (
        "dimension", "catenation")),
)


def feature_group(feature: str) -> str:
    for name, test in FEATURE_GROUPS:
        if test(feature):
            return name
    return "Other descriptors"


def feature_groups(features) -> list:
    """[(group, [positions in features]), ...], groups in display order,
    empty ones left out."""
    found = {}
    for i, feature in enumerate(features):
        found.setdefault(feature_group(feature), []).append(i)
    order = [name for name, _test in FEATURE_GROUPS] + ["Other descriptors"]
    return [(name, found[name]) for name in order if name in found]


def net_code(text: str | None) -> str:
    """The net of a topology cell: an RCSR code; "other" for a net
    outside the reference library; "unstable"; or "" when no net was
    assigned. Reads CoRE's codes and the Void's summaries alike
    ("pcu 6-c, 2-fold interpenetrated", "(3,4)-c net, not in the
    reference library", "not identified: unstable net")."""
    text = (text or "").strip().lower()
    if not text:
        return ""
    if "unstable" in text:
        return "unstable"
    if "split rod sbus" in text and "not in the reference library" in text:
        # Round 70: CoRE leaves a rod framework's net unnamed unless RCSR
        # has it - 272 of the 281 CoRE SI rod frameworks whose split net
        # the Void cannot name have no net in CoRE - so this is "no net",
        # as it was when the Void did not split rods at all.
        return ""
    if "not in the reference library" in text or text == "unlisted":
        return "other"
    if text.startswith(("not ", "no ")):
        return ""
    return text.split()[0]


def net_features(net: str | None, nets=COREMOF_NETS) -> dict:
    code = net_code(net)
    out = {f"net_{n}": 1.0 if code == n else 0.0 for n in nets}
    out["net_other"] = 1.0 if code and code not in nets and code != "unstable" else 0.0
    out["net_unstable"] = 1.0 if code == "unstable" else 0.0
    return out


# ----------------------------------------------------------------------
# coremof-v1 from the training data
# ----------------------------------------------------------------------


def coremof_row(entry_values: dict, linkers: dict | None) -> dict:
    """coremof-v1 and -v2 descriptors of one CoRE MOF 2024 index entry.
    linkers: {"fragments": [element counts...], "graphs": [stored graph
    counts...]} from the linker table, or None when CoRE gives no MOFid
    for the entry."""
    v = entry_values
    oms = v.get("has_oms")
    row = {
        "lcd_A": _number(v.get("lcd_A")), "pld_A": _number(v.get("pld_A")),
        "asa_m2_g": _number(v.get("asa_m2_g")), "nasa_m2_g": _number(v.get("nasa_m2_g")),
        "density_g_cm3": _number(v.get("density_g_cm3")),
        "mean_atomic_mass": _number(v.get("mean_atomic_mass")),
        "dimension": _number(v.get("dimension")), "catenation": _number(v.get("catenation")),
        "has_oms": NAN if oms is None else float(bool(oms)),
    }
    metals = [m for m in (v.get("metals") or "").split(",") if m]
    if not oms_checkable(metals):
        row["has_oms"] = NAN
    row.update(metal_features(metals))
    row.update(linker_features(linkers["fragments"]) if linkers else
               linker_features([]) | {"linker_types": NAN})
    graphs = (linkers or {}).get("graphs")
    row.update(linker_graph_features(
        [dict(zip(LINKER_GRAPH_STORED, stored)) for stored in graphs] if graphs else []))
    row.update(net_features(v.get("topology")))
    return row


# ----------------------------------------------------------------------
# coremof-v1 from a structure
# ----------------------------------------------------------------------


def _organic_parts(structure, bonds=None):
    """(symbols, bonds, {root: member atoms}) for each linker: a
    carbon-containing component of the bond graph with its metals
    removed (as MOFid splits a MOF), that bonds to at least two metal
    atoms - a ligand on a single metal (a coordinated solvent, a
    terminal formate) links nothing. One per distinct composition."""
    from thevoid_core.data.metal_classification import is_metal
    from thevoid_core.services.pore_analysis import major_occupancy_structure

    ordered = major_occupancy_structure(structure)
    if bonds is None or ordered is not structure:
        from thevoid_core.services.bonds.covalent_bond_detector import CovalentBondDetector

        bonds = CovalentBondDetector().detect(ordered)
    symbols = [site.specie.symbol for site in ordered.sites]
    metal = [is_metal(s) for s in symbols]
    parent = list(range(len(symbols)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for bond in bonds:
        if not (metal[bond.atom1] or metal[bond.atom2]):
            parent[find(bond.atom1)] = find(bond.atom2)
    counts, contacts, members = {}, {}, {}
    for i, symbol in enumerate(symbols):
        if not metal[i]:
            counts.setdefault(find(i), {})
            counts[find(i)][symbol] = counts[find(i)].get(symbol, 0) + 1
            members.setdefault(find(i), []).append(i)
    for bond in bonds:
        a, b = bond.atom1, bond.atom2
        if metal[a] == metal[b]:
            continue
        organic, other, image = (b, a, tuple(bond.image)) if metal[a] else \
            (a, b, tuple(-v for v in bond.image))
        contacts.setdefault(find(organic), set()).add((organic, other, image))
    distinct = {}
    for root, c in counts.items():
        if c.get("C") and len(contacts.get(root, ())) >= 2:
            distinct.setdefault(tuple(sorted(c.items())), (c, root))
    return symbols, metal, bonds, find, members, list(distinct.values())


def organic_fragments(structure, bonds=None) -> list:
    """Element counts of each distinct linker (see _organic_parts). On
    124 CoRE SI structures this gives exactly the linker chemistry of
    CoRE's MOFid strings for 118."""
    return [counts for counts, _root in _organic_parts(structure, bonds)[5]]


def organic_linker_graphs(structure, bonds=None) -> list:
    """(symbols, bonded pairs) of each distinct linker, for
    linker_graph_counts: the same linkers as organic_fragments."""
    symbols, metal, bonds, find, members, distinct = _organic_parts(structure, bonds)
    out = []
    for _counts, root in distinct:
        atoms = members[root]
        local = {atom: i for i, atom in enumerate(atoms)}
        edges = [(local[b.atom1], local[b.atom2]) for b in bonds
                 if b.atom1 in local and b.atom2 in local]
        out.append(([symbols[a] for a in atoms], edges))
    return out


def _supported():
    from thevoid_core.services.oms_detection import OMS_SUPPORTED_METALS

    return set(OMS_SUPPORTED_METALS)


def coremof_descriptors(structure, *, samples_per_atom: int = 1000, pores=None, surface=None,
                        oms=None, topology=None) -> tuple[dict, dict]:
    """(coremof-v1 and -v2 descriptors, notes) of a structure, computed under
    CoRE MOF 2024's convention (CCDC radii, 1.655 Å probe). pores,
    surface, oms and topology: results already computed that way
    (internal result objects), so a caller with a cache (thevoid's
    Framework) does not repeat them."""
    from thevoid_core.data.element_radii import CCDCRadiusProvider
    from thevoid_core.data.metal_classification import is_metal
    from thevoid_core.services.bonds.covalent_bond_detector import CovalentBondDetector
    from thevoid_core.services.mof_analysis import bonded_components
    from thevoid_core.services.pore_analysis import analyze_pores, major_occupancy_structure
    from thevoid_core.services.reference.coremof import StructureFacts
    from thevoid_core.services.surface_area import analyze_surface_area

    notes = {}
    radii = CCDCRadiusProvider()
    if pores is None:
        pores = analyze_pores(structure, probe_radius=1.655, radius_provider=radii)
    if surface is None:
        surface = analyze_surface_area(structure, probe_radius=1.655, probe_name="CoRE (1.655 Å)",
                                       radius_provider=radii, n_samples_per_atom=samples_per_atom)
    facts = StructureFacts.of(structure)
    mass = surface.cell_mass_grams
    nasa = surface.pocket_accessible_area * 1.0e-20 / mass if mass else NAN
    row = {
        "lcd_A": _number(pores.lcd), "pld_A": _number(pores.pld),
        "asa_m2_g": _number(surface.channel_asa_per_mass), "nasa_m2_g": _number(nasa),
        "density_g_cm3": _number(facts.density_g_cm3),
        "mean_atomic_mass": _number(facts.mean_atomic_mass),
    }
    ordered = major_occupancy_structure(structure)
    bonds = CovalentBondDetector().detect(ordered)
    components = [c for c in bonded_components(ordered, bonds, is_metal) if c.contains_metal]
    top = max((c.dimensionality for c in components), default=0)
    row["dimension"] = float(top)
    row["catenation"] = float(sum(1 for c in components if c.dimensionality == top)) if top else NAN
    if oms is None:
        try:
            from thevoid_core.services.oms_detection import detect_open_metal_sites
            from thevoid_core.services.site_labels import compute_site_labels

            oms = detect_open_metal_sites(structure, compute_site_labels(structure))
        except Exception as exc:
            notes["has_oms"] = f"open metal sites failed: {type(exc).__name__}: {exc}"
    row["has_oms"] = float(oms.oms_count > 0) if oms is not None else NAN
    if not oms_checkable(facts.metals):
        row["has_oms"] = NAN
        notes.setdefault("has_oms", "open metal sites are not checked for "
                         + ", ".join(sorted(set(facts.metals) - _supported())) + ": left missing")
    row.update(metal_features(sorted(facts.metals)))
    row.update(linker_features(organic_fragments(ordered, bonds)))
    row.update(linker_graph_features(
        [linker_graph_counts(symbols, edges)
         for symbols, edges in organic_linker_graphs(ordered, bonds)]))
    if topology is None:
        try:
            from thevoid_core.services.topology import analyze_topology

            topology = analyze_topology(structure)
        except Exception as exc:
            notes["net"] = f"topology failed: {type(exc).__name__}: {exc}"
    net = None
    if topology is not None:
        net = topology.rcsr or {"not_in_library": "unlisted",
                                "unstable": "unstable"}.get(topology.status)
        if net == "unlisted" and getattr(topology, "rod_sbus", None):
            net = None  # see net_code: CoRE leaves these unnamed
        if net is None:
            # No net (a periodic organic part, a metal-free framework,
            # a failed analysis): every net feature is 0, as for CoRE's
            # entries without a net. Rod SBUs are split at their metals
            # since round 70, as CoRE's CrystalNets does (MIL-53: bpq).
            notes["net"] = f"no net assigned ({topology.summary}): every net feature is 0"
    row.update(net_features(net))
    return row, notes


# ----------------------------------------------------------------------
# void-v1: from a the-void-analyze summary row
# ----------------------------------------------------------------------


def composition_features(formula: str) -> dict:
    from pymatgen.core import Composition

    from thevoid_core.data.metal_classification import is_metal

    try:
        composition = Composition(formula)
    except Exception:
        return {**metal_features([]), "mean_atomic_mass": NAN,
                **{f"{e}_fraction": NAN for e in LINKER_ELEMENTS}}
    amounts = composition.get_el_amt_dict()
    atoms = sum(amounts.values())
    heavy = sum(v for k, v in amounts.items() if k not in ("H", "D", "T"))
    out = {"mean_atomic_mass": composition.weight / atoms if atoms else NAN}
    out.update(metal_features(sorted(k for k in amounts if is_metal(k))))
    out.update({f"{e}_fraction": amounts.get(e, 0.0) / heavy if heavy else NAN
                for e in LINKER_ELEMENTS})
    return out


def void_row(summary_row: dict, nets) -> dict:
    """void-v1 descriptors of a the-void-analyze summary row."""
    oms = summary_row.get("open_metal_sites")
    row = {
        "lcd_A": _number(summary_row.get("lcd_A")), "pld_A": _number(summary_row.get("pld_A")),
        "void_fraction_percent": _number(summary_row.get("void_fraction_percent")),
        "channel_asa_m2_per_g": _number(summary_row.get("channel_asa_m2_per_g")),
        "density_g_cm3": _number(summary_row.get("density_g_cm3")),
        "accessible_dimensionality": _number(summary_row.get("accessible_dimensionality")),
        "has_oms": NAN if oms in (None, "") else float(_number(oms) > 0),
    }
    row.update(composition_features(summary_row.get("formula") or ""))
    row.update(net_features(summary_row.get("topology"), nets))
    try:
        from pymatgen.core import Composition

        from thevoid_core.data.metal_classification import is_metal

        metals = [e.symbol for e in Composition(summary_row.get("formula") or "") if is_metal(e.symbol)]
    except Exception:
        metals = []
    if not oms_checkable(metals):
        row["has_oms"] = NAN  # as coremof-v1: 0 would claim a check that was not made
    return row


def void_feature_names(nets) -> tuple:
    return VOID_V1_BASE + tuple(f"net_{n}" for n in nets) + ("net_other", "net_unstable")
