"""Build an offline formula-only index from public chemical catalogs."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
import csv
from hashlib import file_digest
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

from .casmi_formula import EXPLICIT, format_formula, formula_mass, parse_formula
from .finetune_data import write_json


SOURCES = {
    "coconut": ("molecular_formula", "https://coconut.naturalproducts.net/download", "CC0"),
    "pubchemlite": ("MolecularFormula", "https://doi.org/10.5281/zenodo.22143400", "CC BY 4.0"),
}
ELEMENTS = ("C", "H", *EXPLICIT)
ELEMENT_SET = set(ELEMENTS)


@contextmanager
def csv_stream(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected one CSV in {path}")
            with io.TextIOWrapper(archive.open(members[0]), encoding="utf-8-sig", newline="") as stream:
                yield stream
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield stream


def read_formulas(path, column):
    with csv_stream(path) as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or ()):
            raise ValueError(f"Missing {column!r} in {path}")
        counts = Counter(row[column].strip() for row in reader if row[column])
    result = Counter()
    for formula, frequency in counts.items():
        composition = parse_formula(formula)
        if composition and composition.get("C") and composition.keys() <= ELEMENT_SET:
            result[format_formula(composition)] += frequency
    if not result:
        raise ValueError(f"No supported organic formulas in {path}")
    return result


def build(output, inputs):
    catalogues = {}
    manifest = {}
    for source, path in inputs.items():
        column, citation, license_name = SOURCES[source]
        catalogues[source] = read_formulas(path, column)
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        manifest[source] = {"file": path.name, "sha256": digest, "citation": citation, "license": license_name,
                            "formulas": len(catalogues[source]), "records": sum(catalogues[source].values())}
    write_json(output, {"sources": manifest, "formulas": catalogues})


def load_formula_support(path):
    """Return support in [0, 1]. An absent formula receives neutral evidence."""
    catalogues = json.loads(path.read_text(encoding="utf-8"))["formulas"]
    return Counter({formula: 1.0 for formula in catalogues.get("coconut", {})}) | Counter(
        {formula: 0.5 for formula in catalogues.get("pubchemlite", {})})


class FormulaMassIndex:
    def __init__(self, formulas):
        ordered = sorted((formula_mass(formula), formula) for formula in formulas)
        self.masses = [mass for mass, _ in ordered]
        self.formulas = [formula for _, formula in ordered]

    def near(self, mass, ppm):
        tolerance = mass * ppm * 1e-6
        lo = bisect_left(self.masses, mass - tolerance)
        hi = bisect_right(self.masses, mass + tolerance)
        return self.formulas[lo:hi]


def benchmark(run, index, weight, output):
    import torch

    from .casmi_fragment_mist import CACHE, LOCAL_MIST, MoleculeFormulaRanker, Spectra, evaluate

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    ranker = MoleculeFormulaRanker(run / "selected.ckpt", LOCAL_MIST / "selected.ckpt", CACHE / "data.json", device)
    support = load_formula_support(index)
    result = {"prior_weight": weight}
    for split in ("validation", "test"):
        spectra = Spectra(run / "data" / split, ranker.adducts)
        result[split] = evaluate(ranker.model, spectra, device, 8, ranker.threshold,
                                 formula_support=support, prior_weight=weight)
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coconut", type=Path)
    parser.add_argument("--pubchemlite", type=Path)
    parser.add_argument("--benchmark-run", type=Path, help="Directory with a trained Fragment MIST model and its data")
    parser.add_argument("--index", type=Path, help="Formula index to evaluate")
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {source: getattr(args, source) for source in SOURCES if getattr(args, source) is not None}
    if args.benchmark_run:
        if inputs or not args.index or not math.isfinite(args.weight) or args.weight < 0:
            parser.error("Benchmarking requires --index and a finite nonnegative weight")
        benchmark(args.benchmark_run, args.index, args.weight, args.output)
    elif not inputs or args.index:
        parser.error("Provide at least one catalog")
    else:
        build(args.output, inputs)


if __name__ == "__main__":
    main()
