#!/usr/bin/env python3
"""Merge Neophytes stats with Volketswil (C. stoebe) into one CSV.

Volketswil uses ``centaurea_*`` columns and pixel value 1 for the plant. The
combined table renames those to ``C_stoebe_*``, zero-fills the six known
species on Volketswil rows, and zero-fills ``C_stoebe_*`` on Neophytes rows.
Training ``dataset_stats`` and the explorer catalog both read this file.

    python merge_stats_stoebe.py
"""

import csv
from pathlib import Path

from common import COMBINED_STATS_CSV, DATA_CSV, PHASES, VOLKETSWIL_CSV, load_names, species_columns

KNOWN_SIX = (
    "B_davidii",
    "R_typhina",
    "R_japonica",
    "B_orientalis",
    "S_inaequidens",
    "A_altissima",
)
NEW = "C_stoebe"
OLD = "centaurea"


def _species_field_names(species_names):
    """Column names the combined table must have for every species."""
    fields = []
    for name in species_names:
        fields.append(f"{name}_px")
        for phase in PHASES:
            fields.append(f"{phase}_{name}_px")
        fields.append(f"{name}_m2")
        for phase in PHASES:
            fields.append(f"{phase}_{name}_m2")
        fields.append(f"only_{name}")
    fields.append("only_background")
    for n in range(2, len(species_names) + 1):
        fields.append(f"exactly_{n}_neophytes")
    return fields


def _zero_row(fields):
    return {name: "0" for name in fields}


def _rename_volketswil(raw):
    """Map centaurea_* -> C_stoebe_* and normalize site to Volketswil."""
    out = {}
    for key, value in raw.items():
        if key.startswith(f"{OLD}_") or key.startswith(f"only_{OLD}"):
            out[key.replace(OLD, NEW, 1)] = value
        elif any(key.startswith(f"{phase}_{OLD}_") for phase in PHASES):
            out[key.replace(f"_{OLD}_", f"_{NEW}_", 1)] = value
        else:
            out[key] = value
    out["site"] = "Volketswil"
    return out


def merge():
    if not DATA_CSV.is_file():
        raise SystemExit(f"Missing Neophytes stats: {DATA_CSV}")
    if not VOLKETSWIL_CSV.is_file():
        raise SystemExit(f"Missing Volketswil stats: {VOLKETSWIL_CSV}")

    classes, display_order, _folds = load_names()
    species_names = [s["stats_name"] for s in species_columns(classes, display_order)]
    if NEW not in species_names:
        raise SystemExit(f"{NEW} missing from neophytes_names_colors.yaml")

    species_fields = _species_field_names(species_names)
    meta = ["year", "site", "split", "img_path", "mask_path", "nodata_px", "total_px", "background_px", "background_m2"]

    with DATA_CSV.open(newline="") as fh:
        neo_reader = csv.DictReader(fh)
        neo_rows = list(neo_reader)
        neo_fields = list(neo_reader.fieldnames)

    with VOLKETSWIL_CSV.open(newline="") as fh:
        volk_rows = [_rename_volketswil(row) for row in csv.DictReader(fh)]

    out_fields = list(meta)
    for name in species_fields:
        if name not in out_fields:
            out_fields.append(name)
    # Keep any leftover Neo columns (should already be covered).
    for name in neo_fields:
        if name not in out_fields:
            out_fields.append(name)

    rows = []
    zeros = _zero_row(species_fields)
    for raw in neo_rows:
        row = dict(zeros)
        row.update({k: raw.get(k, "0") for k in out_fields if k in raw or k in zeros})
        for key in meta:
            row[key] = raw.get(key, "")
        for name in species_fields:
            if name not in raw:
                row[name] = "0"
            else:
                row[name] = raw[name]
        rows.append(row)

    for raw in volk_rows:
        row = dict(zeros)
        for key in meta:
            row[key] = raw.get(key, "")
        for name in KNOWN_SIX:
            # Leave zeros for the six known species.
            pass
        for name in species_fields:
            if name in raw:
                row[name] = raw[name]
        # exactly_N: Volketswil CSV had exactly_2..6 for centaurea scheme; recompute simply.
        labelled = 1 if float(row.get(f"{NEW}_px") or 0) > 0 else 0
        row["only_background"] = "1" if labelled == 0 else "0"
        row[f"only_{NEW}"] = "1" if labelled == 1 else "0"
        for n in range(2, len(species_names) + 1):
            row[f"exactly_{n}_neophytes"] = "1" if labelled == n else "0"
        rows.append(row)

    COMBINED_STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = COMBINED_STATS_CSV.with_suffix(".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "0") for k in out_fields})
    tmp.replace(COMBINED_STATS_CSV)
    print(f"Wrote {len(rows)} rows to {COMBINED_STATS_CSV}")
    print(f"  Neophytes {len(neo_rows)} + Volketswil {len(volk_rows)}")


if __name__ == "__main__":
    merge()