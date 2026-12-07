"""Dataset loading for the CCKM study.

All sixteen datasets are public benchmarks; the copies used in the study
are stored in data/.

  * Shape sets (Flame, Pathbased, Aggregation, R15, D31, Jain, Compound)
    and FCPS sets (Tetra, Chainlink): ARFF files taken from the
    clustering-benchmark collection (github.com/deric/clustering-benchmark).
  * UCI sets (Iris, Ecoli, Wine, Glass, Yeast, Vehicle): ARFF files from
    the same collection. Seeds: CSV copy of the UCI seeds dataset.

Every loader returns (X_raw, y, k): the raw numeric features, the integer
ground-truth labels and the number of classes.

Usage:  python datasets.py     (prints n, d and k of every dataset)
"""
import io
import re
import numpy as np

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _load_arff(path):
    """ARFF reader driven by the @attribute declarations: numeric
    attributes become features; the attribute named 'class' (or, failing
    that, the last nominal attribute) becomes the label; any other
    non-numeric attribute (e.g. an instance-name string) is dropped."""
    attrs, data_lines, in_data = [], [], False
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@attribute"):
                m = re.match(r"@attribute\s+(?:'([^']+)'|(\S+))\s+(.*)",
                             line, re.I)
                attrs.append(((m.group(1) or m.group(2)),
                              m.group(3).strip()))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                data_lines.append(line)
    numeric_idx, class_idx = [], None
    nominal_idx = []
    for i, (name, typ) in enumerate(attrs):
        if name.lower() in ("class", "class_attribute", "type"):
            class_idx = i
        elif typ.upper() in ("REAL", "NUMERIC", "INTEGER") \
                or typ.upper().startswith("REAL"):
            numeric_idx.append(i)
        elif typ.startswith("{"):
            nominal_idx.append(i)
    if class_idx is None:
        class_idx = nominal_idx[-1] if nominal_idx else len(attrs) - 1
        numeric_idx = [i for i in numeric_idx if i != class_idx]
    rows, labels = [], []
    for ln in data_lines:
        sep = "," if "," in ln else None       # some ARFFs are space-separated
        parts = [p.strip().strip("'\"") for p in ln.split(sep)]
        if len(parts) != len(attrs):
            continue
        try:
            rows.append([float(parts[i]) for i in numeric_idx])
        except ValueError:
            continue
        labels.append(parts[class_idx])
    X = np.asarray(rows, dtype=float)
    uniq = {v: i for i, v in enumerate(sorted(set(labels)))}
    y = np.asarray([uniq[v] for v in labels], dtype=int)
    return X, y


def load_all():
    """Return dict name -> (X_raw, y, k)."""
    out = {}
    spec = [
        ("Iris",        f"{DATA_DIR}/real_iris.arff",  3),
        ("Seeds",       None,                          3),   # csv special-case
        ("Ecoli",       f"{DATA_DIR}/real_ecoli.arff", 8),
        ("Tetra",       f"{DATA_DIR}/tetra.arff",      4),
        ("Chainlink",   f"{DATA_DIR}/chainlink.arff",  2),
        ("Flame",       f"{DATA_DIR}/flame.arff",      2),
        ("Pathbased",   f"{DATA_DIR}/pathbased.arff",  3),
        ("Aggregation", f"{DATA_DIR}/aggregation.arff", 7),
        ("R15",         f"{DATA_DIR}/R15.arff",        15),
        ("D31",         f"{DATA_DIR}/D31.arff",        31),
        ("Jain",        f"{DATA_DIR}/jain.arff",       2),
        ("Compound",    f"{DATA_DIR}/compound.arff",   6),
        ("Wine",        f"{DATA_DIR}/real_wine.arff",  3),
        ("Glass",       f"{DATA_DIR}/real_glass.arff", 6),
        ("Yeast",       f"{DATA_DIR}/real_yeast.arff", 10),
        ("Vehicle",     f"{DATA_DIR}/real_vehicle.arff", 4),
    ]
    for name, path, k in spec:
        if name == "Seeds":
            arr = np.loadtxt(f"{DATA_DIR}/seeds.csv", delimiter=",")
            X, y = arr[:, :-1], arr[:, -1].astype(int) - 1
        else:
            X, y = _load_arff(path)
        out[name] = (X, y, k)
    return out


if __name__ == "__main__":
    for name, (X, y, k) in load_all().items():
        print(f"{name:12s} n={X.shape[0]:5d} d={X.shape[1]} k={k} "
              f"classes={len(set(y.tolist()))}")
