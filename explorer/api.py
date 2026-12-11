"""Tile explorer API. Queried with DuckDB over the Parquet catalog.

Run from this directory, with its virtualenv:

    uvicorn api:app --port 8000
"""

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import threading
import time
from datetime import date, datetime
from pathlib import Path

import duckdb
import numpy as np
import rasterio
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from common import (
    CACHE,
    EMPTY_RGB,
    FOLDS,
    GRID_PARQUET,
    MASKS_DIR,
    META_PARQUET,
    PHASE_COLORS,
    PHASE_LABELS,
    PHASES,
    ROLES,
    STAGE_MASKS_DIR,
    THUMB_PX,
    TILES_PARQUET,
    THUMBS_DIR,
    TRAIN_STAGES,
    load_names,
    resolve_data_path,
    species_columns,
    tile_id,
)
from segment import (
    SegmentFailed,
    SegmentUnavailable,
    catalog as segment_catalog,
    run as segment_run,
)
import jobs as train_jobs
import predict_client
import run_tiles
import wandb_query
from runtime import LOG_DIR, TrainEnvError, gpu_lock
from vision import catalog, load_source, render

CLASSES, DISPLAY_ORDER, CV_FOLDS = load_names()
SPECIES = species_columns(CLASSES, DISPLAY_ORDER)
SPECIES_NAMES = [s["stats_name"] for s in SPECIES]
SPECIES_BY_NAME = {s["stats_name"]: s for s in SPECIES}
# DuckDB has no boolean XOR operator. <> on booleans is exclusive-or, and
# nesting it is the parity of the list (odd count of selected species).
SPECIES_OPS = ("or", "and", "xor", "nor", "nand")

NODATA_BINS = (
    ("lt_1", "under 1%"),
    ("p1_5", "1–5%"),
    ("p5_10", "5–10%"),
    ("p10_25", "10–25%"),
    ("p25_50", "25–50%"),
    ("ge_50", "50% or more"),
)

SORTS = {
    "label_m2": "label_m2 DESC, tile_id",
    "nodata_frac": "nodata_frac DESC, tile_id",
    "acq_date": "acq_date NULLS LAST, tile_id",
    "site_name": "site_name, flight, acq_date, tile_id",
}

# Empty margin is empty pixels divided by every pixel in the tile.
NODATA_MIN = 0.0
NODATA_MAX = 1.0
# A 2048 px tile at the coarsest ground sampling distance here (~3 mm)
# covers about 38.6 m². 40 leaves a little room past that and rejects
# areas no tile can have.
M2_MIN = 0.0
M2_MAX = 40.0
for _name in SPECIES_NAMES:
    SORTS[f"{_name}_m2"] = f"{_name}_m2 DESC, tile_id"


def _stage_area_expr(phase):
    terms = " + ".join(f"COALESCE({phase}_{name}_m2, 0)" for name in SPECIES_NAMES)
    return f"({terms})"


for _phase in TRAIN_STAGES:
    SORTS[f"{_phase}_m2"] = f"{_stage_area_expr(_phase)} DESC, tile_id"

app = FastAPI(title="Neophyte tile explorer")


@app.on_event("startup")
def _start_train_queue():
    train_jobs.start_scheduler()
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
MASKS_DIR.mkdir(parents=True, exist_ok=True)
STAGE_MASKS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/thumbs", StaticFiles(directory=THUMBS_DIR), name="thumbs")
app.mount("/masks", StaticFiles(directory=MASKS_DIR), name="masks")
app.mount("/stage-masks", StaticFiles(directory=STAGE_MASKS_DIR), name="stage-masks")


def _require_catalog():
    if not TILES_PARQUET.is_file():
        raise HTTPException(status_code=503, detail="Catalog missing. Run explorer/build_catalog.py.")


def _label_ids(mask_path):
    """Class ids present in the label tile.

    The mask thumbnail is a lossy WebP, so its colors are not the class ids.
    Band 1 of the GeoTIFF is: 0 background, 1–7 species, 254 unlabelled, 255 uncertain.
    Volketswil stores C. stoebe as pixel 1; that is remapped to class 7 here.
    """
    from common import remap_mask_classes

    path = resolve_data_path(mask_path)
    try:
        with rasterio.open(path) as src:
            values = np.unique(remap_mask_classes(src.read(1), path))
    except (OSError, rasterio.errors.RasterioIOError):
        return None
    return [int(v) for v in values.tolist()]


def _fold(fold):
    if fold not in FOLDS:
        raise HTTPException(status_code=400, detail=f"fold must be one of {', '.join(FOLDS)}")
    return fold


def _jsonify(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _fetch(sql, params):
    con = duckdb.connect()
    try:
        con.execute(sql, params)
        columns = [d[0] for d in con.description]
        return [
            {key: _jsonify(value) for key, value in zip(columns, row)}
            for row in con.fetchall()
        ]
    finally:
        con.close()


def _source():
    """FROM clause. Raster meta is joined when the thumbnail pass has written it."""
    if META_PARQUET.is_file():
        return (
            "FROM read_parquet(?) t LEFT JOIN read_parquet(?) m USING (tile_id)",
            [str(TILES_PARQUET), str(META_PARQUET)],
        )
    return (
        "FROM read_parquet(?) t",
        [str(TILES_PARQUET)],
    )


def _m2_column(name):
    if not name or name == "label_m2":
        return "label_m2"
    if name not in SPECIES_BY_NAME:
        raise HTTPException(status_code=400, detail="m2_species must be label_m2 or a species stats name")
    return f"{name}_m2"


def _species_clause(species, species_op):
    op = (species_op or "or").strip().lower()
    if op not in SPECIES_OPS:
        raise HTTPException(
            status_code=400,
            detail=f"species_op must be one of {', '.join(SPECIES_OPS)}",
        )
    parts = []
    for name in species:
        if name not in SPECIES_BY_NAME:
            raise HTTPException(status_code=400, detail=f"unknown species {name}")
        parts.append(f"({name}_px > 0)")
    if not parts:
        return None
    if op == "xor":
        inner = parts[0]
        for part in parts[1:]:
            inner = f"({inner} <> {part})"
    else:
        join = "AND" if op in ("and", "nand") else "OR"
        inner = parts[0] if len(parts) == 1 else "(" + f" {join} ".join(parts) + ")"
    if op in ("nor", "nand"):
        return f"(NOT ({inner}))"
    return inner if len(parts) == 1 else f"({inner})"


def _stage_clause(stages, species):
    """Tiles with labelled pixels in any chosen stage.

    When species chips are on, only those species count. Otherwise any species.
    """
    chosen = []
    for stage in stages:
        if stage not in TRAIN_STAGES:
            names = ", ".join(TRAIN_STAGES)
            raise HTTPException(status_code=400, detail=f"stage must be one of {names}")
        if stage not in chosen:
            chosen.append(stage)
    if not chosen:
        return None
    names = species if species else SPECIES_NAMES
    parts = [f"({stage}_{name}_px > 0)" for stage in chosen for name in names]
    if not parts:
        return None
    return "(" + " OR ".join(parts) + ")"


def _where(
    fold, role, split, site, flight, year, month, species, labelled,
    nodata_min, nodata_max, min_m2, m2_species, include_role=True,
    background_only=False, max_m2=None, species_op="or", stages=None,
):
    if nodata_min is not None and nodata_max is not None and nodata_min > nodata_max:
        raise HTTPException(status_code=400, detail="empty margin min cannot be greater than max")
    if min_m2 is not None and max_m2 is not None and min_m2 > max_m2:
        raise HTTPException(status_code=400, detail="min m² cannot be greater than max m²")
    clauses = []
    params = []
    if include_role and role and role != "all":
        if role not in ROLES:
            raise HTTPException(status_code=400, detail=f"role must be one of {', '.join(ROLES)} or all")
        clauses.append(f"{fold}_role = ?")
        params.append(role)
    if split:
        if split not in ("train", "val", "test"):
            raise HTTPException(status_code=400, detail="split must be train, val, or test")
        clauses.append("split = ?")
        params.append(split)
    if site:
        clauses.append("site_name = ?")
        params.append(site)
    if flight:
        clauses.append("flight = ?")
        params.append(flight)
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    if month is not None:
        clauses.append("month = ?")
        params.append(month)
    if species:
        clauses.append(_species_clause(species, species_op))
    if stages:
        clauses.append(_stage_clause(stages, species))
    if labelled:
        clauses.append("labelled")
    if background_only:
        clauses.append("NOT labelled")
    if nodata_min is not None:
        clauses.append("nodata_frac >= ?")
        params.append(nodata_min)
    if nodata_max is not None:
        clauses.append("nodata_frac <= ?")
        params.append(nodata_max)
    if min_m2 is not None or max_m2 is not None:
        column = _m2_column(m2_species)
        if min_m2 is not None:
            clauses.append(f"{column} >= ?")
            params.append(min_m2)
        if max_m2 is not None:
            clauses.append(f"{column} <= ?")
            params.append(max_m2)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def _present(row):
    return [name for name in SPECIES_NAMES if (row.get(f"{name}_px") or 0) > 0]


_CELL = re.compile(r"(\d+_\d+)\.[A-Za-z0-9]+$")


def _grid_cell(path):
    """Row and column suffix of a tile filename, such as ``01_67``.

    Flights of one site are cut on the same grid, so the suffix is the same
    spot in every season.
    """
    match = _CELL.search(os.path.basename(str(path)))
    return match.group(1) if match else None


def _seasons(site_name, img_path):
    """Every flight of this site, and the tile at this spot when it was cut."""
    cell = _grid_cell(img_path)
    if not site_name or not cell:
        return []
    rows = _fetch(
        """
        WITH flights AS (
            SELECT flight,
                   MIN(acq_date) AS acq_date,
                   MIN("year") AS year,
                   MIN(month) AS month
            FROM read_parquet(?)
            WHERE site_name = ?
            GROUP BY flight
        ),
        here AS (
            SELECT tile_id, flight
            FROM read_parquet(?)
            WHERE site_name = ?
              AND regexp_extract(img_path, '(\\d+_\\d+)\\.[A-Za-z0-9]+$', 1) = ?
        )
        SELECT f.flight, f.year, f.month, f.acq_date, h.tile_id
        FROM flights f
        LEFT JOIN here h USING (flight)
        ORDER BY f.acq_date, f.flight
        """,
        [str(TILES_PARQUET), site_name, str(TILES_PARQUET), site_name, cell],
    )
    return [
        {
            "tile_id": row["tile_id"],
            "flight": row["flight"],
            "year": row["year"],
            "month": row["month"],
            "acq_date": row["acq_date"],
        }
        for row in rows
    ]


def _tile_brief(row):
    return {
        "tile_id": row["tile_id"],
        "site_name": row["site_name"],
        "flight": row["flight"],
        "site": row["site"],
        "year": row["year"],
        "month": row["month"],
        "acq_date": row["acq_date"],
        "split": row["split"],
        "cv_role": row["cv_role"],
        "labelled": row["labelled"],
        "label_m2": row["label_m2"],
        "nodata_frac": row["nodata_frac"],
        "n_species": row["n_species"],
        "species": _present(row),
        "thumb": f"/thumbs/{row['tile_id']}.webp",
        "mask": f"/masks/{row['tile_id']}.webp",
        "stage_mask": f"/stage-masks/{row['tile_id']}.webp" if row.get("labelled") else None,
    }


@app.get("/api/facets")
def facets():
    _require_catalog()
    flights = _fetch(
        """
        SELECT site_name, flight,
               MIN(acq_date) AS acq_date,
               MIN(year) AS year,
               MIN(month) AS month,
               COUNT(*)::BIGINT AS tiles
        FROM read_parquet(?)
        GROUP BY 1, 2
        ORDER BY 1, 3, 2
        """,
        [str(TILES_PARQUET)],
    )
    years = _fetch(
        "SELECT DISTINCT year FROM read_parquet(?) WHERE year IS NOT NULL ORDER BY 1",
        [str(TILES_PARQUET)],
    )
    months = _fetch(
        "SELECT DISTINCT month FROM read_parquet(?) WHERE month IS NOT NULL ORDER BY 1",
        [str(TILES_PARQUET)],
    )
    return {
        "sites": sorted({row["site_name"] for row in flights}),
        "flights": flights,
        "years": [row["year"] for row in years],
        "months": [row["month"] for row in months],
        "species": [
            {"id": s["id"], "stats_name": s["stats_name"], "name": s["name"], "color": s["color"]}
            for s in SPECIES
        ],
        "phases": [
            {"phase": phase, "label": PHASE_LABELS[phase], "color": PHASE_COLORS[phase]}
            for phase in PHASES
        ],
        "folds": {fold: {"test_sites": sites} for fold, sites in CV_FOLDS.items()},
        "sorts": list(SORTS),
        "bounds": {
            "nodata_min": NODATA_MIN,
            "nodata_max": NODATA_MAX,
            "m2_min": M2_MIN,
            "m2_max": M2_MAX,
        },
    }


@app.get("/api/tiles")
def tiles(
    fold: str = "cv3",
    role: str = "train",
    split: str | None = None,
    site: str | None = None,
    flight: str | None = None,
    year: int | None = None,
    month: int | None = None,
    species: list[str] = Query(default=[]),
    species_op: str = "or",
    stage: list[str] = Query(default=[]),
    labelled: bool = False,
    background_only: bool = False,
    nodata_min: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    nodata_max: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    min_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    max_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    m2_species: str | None = None,
    sort: str = "label_m2",
    limit: int = Query(default=60, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    _require_catalog()
    fold = _fold(fold)
    if sort not in SORTS:
        raise HTTPException(status_code=400, detail=f"sort must be one of {', '.join(SORTS)}")
    where, params = _where(
        fold, role, split, site, flight, year, month, species, labelled,
        nodata_min, nodata_max, min_m2, m2_species,
        background_only=background_only, max_m2=max_m2, species_op=species_op,
        stages=stage,
    )
    px_cols = ", ".join(f"{name}_px" for name in SPECIES_NAMES)
    source, source_params = "FROM read_parquet(?) t", [str(TILES_PARQUET)]
    count_sql = f"SELECT COUNT(*)::BIGINT AS total {source} {where}"
    total = _fetch(count_sql, source_params + params)[0]["total"]
    list_sql = f"""
        SELECT tile_id, site_name, flight, site, year, month, acq_date, split,
               {fold}_role AS cv_role, labelled, label_m2, nodata_frac, n_species,
               {px_cols}
        {source}
        {where}
        ORDER BY {SORTS[sort]}
        LIMIT ? OFFSET ?
    """
    rows = _fetch(list_sql, source_params + params + [limit, offset])
    return {"total": total, "limit": limit, "offset": offset, "tiles": [_tile_brief(row) for row in rows]}


@app.get("/api/tiles/{tile_id}")
def tile_detail(tile_id: str):
    _require_catalog()
    if len(tile_id) != 16 or any(c not in "0123456789abcdef" for c in tile_id):
        raise HTTPException(status_code=400, detail="tile_id must be 16 hex characters")
    source, source_params = _source()
    width_cols = (
        "m.width AS width, m.height AS height, m.gsd_mm AS gsd_mm"
        if META_PARQUET.is_file()
        else "NULL::INTEGER AS width, NULL::INTEGER AS height, NULL::DOUBLE AS gsd_mm"
    )
    rows = _fetch(
        f"SELECT t.*, {width_cols} {source} WHERE t.tile_id = ?",
        source_params + [tile_id],
    )
    if not rows:
        raise HTTPException(status_code=404, detail="tile not found")
    row = rows[0]
    species = []
    for spec in SPECIES:
        name = spec["stats_name"]
        species.append({
            "id": spec["id"],
            "stats_name": name,
            "name": spec["name"],
            "color": spec["color"],
            "px": row[f"{name}_px"],
            "m2": row[f"{name}_m2"],
            "phases": [
                {
                    "phase": phase,
                    "label": PHASE_LABELS[phase],
                    "color": PHASE_COLORS[phase],
                    "px": row[f"{phase}_{name}_px"],
                    "m2": row[f"{phase}_{name}_m2"],
                }
                for phase in PHASES
            ],
        })
    return {
        "tile_id": row["tile_id"],
        "img_path": row["img_path"],
        "mask_path": row["mask_path"],
        "site_name": row["site_name"],
        "flight": row["flight"],
        "site": row["site"],
        "year": row["year"],
        "month": row["month"],
        "acq_date": row["acq_date"],
        "split": row["split"],
        "nodata_px": row["nodata_px"],
        "total_px": row["total_px"],
        "nodata_frac": row["nodata_frac"],
        "width": row["width"],
        "height": row["height"],
        "gsd_mm": row["gsd_mm"],
        "labelled": row["labelled"],
        "n_species": row["n_species"],
        "label_m2": row["label_m2"],
        "background": {"px": row["background_px"], "m2": row["background_m2"]},
        "roles": {fold: row[f"{fold}_role"] for fold in FOLDS},
        "pool": row.get("pool") or "cv",
        "species": species,
        "label_ids": _label_ids(row["mask_path"]),
        "thumb": f"/thumbs/{row['tile_id']}.webp",
        "mask": f"/masks/{row['tile_id']}.webp",
        "stage_mask": f"/stage-masks/{row['tile_id']}.webp" if row["labelled"] else None,
        "seasons": _seasons(row["site_name"], row["img_path"]),
    }


class PreviewIn(BaseModel):
    max_edge: int = 512
    ops: list[dict] = Field(default_factory=list)


def _tile_paths(tile_id):
    if len(tile_id) != 16 or any(c not in "0123456789abcdef" for c in tile_id):
        raise HTTPException(status_code=400, detail="tile_id must be 16 hex characters")
    _require_catalog()
    rows = _fetch(
        "SELECT img_path, mask_path FROM read_parquet(?) WHERE tile_id = ?",
        [str(TILES_PARQUET), tile_id],
    )
    if not rows:
        raise HTTPException(status_code=404, detail="tile not found")
    image = resolve_data_path(rows[0]["img_path"])
    if not image.is_file():
        raise HTTPException(status_code=404, detail="tile image is not on disk")
    mask = resolve_data_path(rows[0]["mask_path"]) if rows[0].get("mask_path") else None
    return image, mask


def _tile_image_path(tile_id):
    image, _mask = _tile_paths(tile_id)
    return image


@app.get("/api/vision/ops")
def vision_ops():
    """Whitelist of preview filters and their slider ranges."""
    return catalog()


@app.post("/api/tiles/{tile_id}/preview")
def tile_preview(tile_id: str, body: PreviewIn):
    """Filtered preview and histogram. The JPEG is not written to disk."""
    path = _tile_image_path(tile_id)
    try:
        rgb, alpha, elev = load_source(tile_id, path, body.max_edge)
        return render(rgb, alpha, body.ops, elev=elev)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SegmentIn(BaseModel):
    model: str = "yoloe-26s"
    max_edge: int = 512
    conf: float = 0.25
    texts: list[str] = Field(default_factory=list)
    points: list[dict] = Field(default_factory=list)
    boxes: list[dict] = Field(default_factory=list)


@app.get("/api/segment/models")
def segment_models():
    """Whitelist of zero-shot segmentation models and species phrases."""
    return segment_catalog()


@app.post("/api/tiles/{tile_id}/segment")
def tile_segment(tile_id: str, body: SegmentIn):
    """Instance overlay for one tile. The PNG is not written to disk."""
    path = _tile_image_path(tile_id)
    try:
        rgb, alpha, _elev = load_source(tile_id, path, body.max_edge)
        return segment_run(
            rgb,
            alpha,
            model=body.model,
            max_edge=body.max_edge,
            conf=body.conf,
            texts=body.texts,
            points=body.points,
            boxes=body.boxes,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SegmentUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SegmentFailed as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


EXPLAIN_MODES = ("none", "gradcam", "saliency", "confidence", "entropy")


class PredictIn(BaseModel):
    ckpt: str
    explain: str = "gradcam"
    target_class: int | None = Field(default=None, ge=0, le=max(0, len(CLASSES) - 1))
    force: bool = False


class TraceIn(BaseModel):
    ckpt: str


WANDB_CACHE_TTL = 600
WANDB_CACHE_FILE = CACHE / "wandb_runs.json"
_wandb_lock = threading.Lock()
_wandb_cache = {
    "until": 0.0,
    "body": None,
    "refreshing": False,
    "thread": None,
}

PRED_DIR = CACHE / "predictions"
PRED_INDEX = PRED_DIR / "index.json"
PRED_VERSION = 1
PRED_CAP_BYTES = 2 * 1024 ** 3
TRACE_DIR = CACHE / "traces"
TRACE_INDEX = TRACE_DIR / "index.json"
TRACE_VERSION = 2
TRACE_CAP_BYTES = 1024 ** 3
_pred_lock = threading.RLock()


def _file_sig(path):
    if path is None or not path.is_file():
        return ""
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}"


def _pred_key(image, mask, ckpt, explain, target_class):
    raw = "\n".join([
        str(PRED_VERSION),
        _file_sig(image),
        _file_sig(mask),
        _file_sig(ckpt),
        explain,
        "" if target_class is None else str(int(target_class)),
    ])
    return hashlib.sha256(raw.encode()).hexdigest()


def _load_pred_index():
    if not PRED_INDEX.is_file():
        return {}
    try:
        data = json.loads(PRED_INDEX.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_pred_index(index):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PRED_INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(index))
    os.replace(tmp, PRED_INDEX)


def _pred_stats_unlocked(index):
    return {
        "count": len(index),
        "bytes": sum(int(item.get("bytes") or 0) for item in index.values()),
    }


def _drop_pred(index, key):
    path = PRED_DIR / f"{key}.json"
    try:
        path.unlink()
    except OSError:
        pass
    index.pop(key, None)


def _prune_preds(index):
    total = _pred_stats_unlocked(index)["bytes"]
    if total <= PRED_CAP_BYTES:
        return
    ordered = sorted(index.items(), key=lambda item: item[1].get("saved_at") or 0)
    for key, item in ordered:
        if total <= PRED_CAP_BYTES:
            break
        _drop_pred(index, key)
        total -= int(item.get("bytes") or 0)


def _remember_pred(key, meta, payload):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    saved_at = time.time()
    path = PRED_DIR / f"{key}.json"
    tmp = PRED_DIR / f".{key}.tmp"
    tmp.write_text(json.dumps({
        "saved_at": saved_at,
        **meta,
        "payload": payload,
    }))
    os.replace(tmp, path)
    with _pred_lock:
        index = _load_pred_index()
        index[key] = {**meta, "saved_at": saved_at, "bytes": path.stat().st_size}
        _prune_preds(index)
        _write_pred_index(index)
    return saved_at


def _read_pred(key):
    path = PRED_DIR / f"{key}.json"
    try:
        data = json.loads(path.read_text())
        payload = data.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("bad cache")
    except (OSError, json.JSONDecodeError, ValueError):
        with _pred_lock:
            index = _load_pred_index()
            if key in index:
                _drop_pred(index, key)
                _write_pred_index(index)
        return None
    out = dict(payload)
    out["cached"] = True
    out["saved_at"] = data.get("saved_at")
    return out


def _matching_preds(index, tile_id, image, mask, ckpt):
    image_sig = _file_sig(image)
    mask_sig = _file_sig(mask)
    ckpt_sig = _file_sig(ckpt)
    ckpt_path = str(ckpt)
    found = []
    for key, item in index.items():
        if item.get("tile_id") != tile_id or item.get("ckpt") != ckpt_path:
            continue
        if item.get("image_sig") != image_sig or item.get("mask_sig") != mask_sig:
            continue
        if item.get("ckpt_sig") != ckpt_sig:
            continue
        found.append((item.get("saved_at") or 0, key))
    found.sort()
    return found


def _trace_key(image, mask, ckpt):
    raw = "\n".join([
        str(TRACE_VERSION),
        _file_sig(image),
        _file_sig(mask),
        _file_sig(ckpt),
    ])
    return hashlib.sha256(raw.encode()).hexdigest()


def _load_trace_index():
    if not TRACE_INDEX.is_file():
        return {}
    try:
        data = json.loads(TRACE_INDEX.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_trace_index(index):
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TRACE_INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(index))
    os.replace(tmp, TRACE_INDEX)


def _drop_trace(index, key):
    path = TRACE_DIR / f"{key}.json"
    try:
        path.unlink()
    except OSError:
        pass
    index.pop(key, None)


def _prune_traces(index):
    total = sum(int(item.get("bytes") or 0) for item in index.values())
    if total <= TRACE_CAP_BYTES:
        return
    ordered = sorted(index.items(), key=lambda item: item[1].get("saved_at") or 0)
    for key, item in ordered:
        if total <= TRACE_CAP_BYTES:
            break
        _drop_trace(index, key)
        total -= int(item.get("bytes") or 0)


def _remember_trace(key, meta, payload):
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    saved_at = time.time()
    path = TRACE_DIR / f"{key}.json"
    tmp = TRACE_DIR / f".{key}.tmp"
    tmp.write_text(json.dumps({"saved_at": saved_at, **meta, "payload": payload}))
    os.replace(tmp, path)
    with _pred_lock:
        index = _load_trace_index()
        index[key] = {**meta, "saved_at": saved_at, "bytes": path.stat().st_size}
        _prune_traces(index)
        _write_trace_index(index)
    return saved_at


def _read_trace(key):
    path = TRACE_DIR / f"{key}.json"
    try:
        data = json.loads(path.read_text())
        payload = data.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("bad cache")
    except (OSError, json.JSONDecodeError, ValueError):
        with _pred_lock:
            index = _load_trace_index()
            if key in index:
                _drop_trace(index, key)
                _write_trace_index(index)
        return None
    out = dict(payload)
    out["cached"] = True
    out["saved_at"] = data.get("saved_at")
    return out


def _resolve_predict(tile_id, ckpt_path):
    try:
        ckpt = predict_client.resolve_checkpoint(ckpt_path)
    except predict_client.PredictError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    image, mask = _tile_paths(tile_id)
    return image, mask, ckpt


@app.get("/api/checkpoints")
def checkpoints():
    """Trained checkpoints under lightning_logs. Reading them does not use the GPU."""
    return predict_client.list_checkpoints()


@app.get("/api/predictions/cache")
def prediction_cache():
    """How many saved predictions are on disk. Does not use the GPU."""
    with _pred_lock:
        return _pred_stats_unlocked(_load_pred_index())


@app.delete("/api/predictions/cache")
def clear_prediction_cache():
    """Delete every saved prediction. Does not unload the model."""
    with _pred_lock:
        index = _load_pred_index()
        for key in list(index):
            _drop_pred(index, key)
        _write_pred_index(index)
        return _pred_stats_unlocked(index)


@app.get("/api/tiles/{tile_id}/predict/marks")
def tile_predict_marks(tile_id: str):
    """Checkpoints that still have a saved prediction for this tile."""
    image, mask = _tile_paths(tile_id)
    image_sig = _file_sig(image)
    mask_sig = _file_sig(mask)
    with _pred_lock:
        index = _load_pred_index()
    paths = set()
    for item in index.values():
        if item.get("tile_id") != tile_id:
            continue
        if item.get("image_sig") != image_sig or item.get("mask_sig") != mask_sig:
            continue
        ckpt = item.get("ckpt")
        if not ckpt or item.get("ckpt_sig") != _file_sig(Path(ckpt)):
            continue
        paths.add(ckpt)
    return {"checkpoints": sorted(paths)}


@app.get("/api/tiles/{tile_id}/predict/saved")
def tile_predict_saved(tile_id: str, ckpt: str = Query(min_length=1)):
    """Newest saved prediction for this tile and checkpoint, or 404.

    A batch run stores a thumbnail instead of a full prediction. That thumbnail
    is returned here so opening the tile still shows the mask.
    """
    image, mask, resolved = _resolve_predict(tile_id, ckpt)
    with _pred_lock:
        found = _matching_preds(_load_pred_index(), tile_id, image, mask, resolved)
    if found:
        payload = _read_pred(found[-1][1])
        if payload is not None:
            return payload
    batch = _saved_from_batch(tile_id, image, mask, resolved)
    if batch is None:
        raise HTTPException(status_code=404, detail="no saved prediction")
    return batch


@app.delete("/api/tiles/{tile_id}/predict/saved")
def tile_predict_clear(tile_id: str, ckpt: str = Query(min_length=1)):
    """Delete saved predictions for this tile and checkpoint."""
    _image, _mask, resolved = _resolve_predict(tile_id, ckpt)
    ckpt_path = str(resolved)
    with _pred_lock:
        index = _load_pred_index()
        for key, item in list(index.items()):
            if item.get("tile_id") == tile_id and item.get("ckpt") == ckpt_path:
                _drop_pred(index, key)
        _write_pred_index(index)
        return _pred_stats_unlocked(index)


@app.post("/api/predict/release")
def predict_release():
    """Unload the prediction checkpoint. A training job is left running."""
    if train_jobs.training_active():
        raise HTTPException(status_code=409, detail="A training job is using the GPU.")
    try:
        return predict_client.release()
    except TrainEnvError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except predict_client.PredictError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/tiles/{tile_id}/predict")
def tile_predict(tile_id: str, body: PredictIn):
    """Class mask from a trained checkpoint. A saved result skips the GPU."""
    if body.explain not in EXPLAIN_MODES:
        names = ", ".join(EXPLAIN_MODES)
        raise HTTPException(status_code=400, detail=f"explain must be one of {names}")
    image, mask, ckpt = _resolve_predict(tile_id, body.ckpt)
    key = _pred_key(image, mask, ckpt, body.explain, body.target_class)
    if not body.force:
        hit = _read_pred(key)
        if hit is not None:
            return hit
    if train_jobs.training_active():
        raise HTTPException(status_code=409, detail="A training job is using the GPU.")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="The GPU is busy.")
    try:
        if train_jobs.training_active():
            raise HTTPException(status_code=409, detail="A training job is using the GPU.")
        try:
            payload = predict_client.request({
                "cmd": "predict",
                "ckpt": str(ckpt),
                "image": str(image),
                "mask": None if mask is None else str(mask),
                "explain": body.explain,
                "target_class": body.target_class,
            })
        except TrainEnvError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except predict_client.PredictError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not payload.get("ok"):
            raise HTTPException(status_code=400, detail=payload.get("error") or "prediction failed")
        payload.pop("ok", None)
        saved_at = _remember_pred(key, {
            "tile_id": tile_id,
            "ckpt": str(ckpt),
            "image_sig": _file_sig(image),
            "mask_sig": _file_sig(mask),
            "ckpt_sig": _file_sig(ckpt),
            "explain": body.explain,
            "target_class": body.target_class,
        }, payload)
        payload["cached"] = False
        payload["saved_at"] = saved_at
        return payload
    finally:
        gpu_lock.release()


@app.post("/api/tiles/{tile_id}/trace")
def tile_trace(tile_id: str, body: TraceIn):
    """Pictures from one forward pass. A saved trace skips the GPU."""
    image, mask, ckpt = _resolve_predict(tile_id, body.ckpt)
    key = _trace_key(image, mask, ckpt)
    hit = _read_trace(key)
    if hit is not None:
        return hit
    if train_jobs.training_active():
        raise HTTPException(status_code=409, detail="A training job is using the GPU.")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="The GPU is busy.")
    try:
        if train_jobs.training_active():
            raise HTTPException(status_code=409, detail="A training job is using the GPU.")
        try:
            payload = predict_client.request({
                "cmd": "trace",
                "ckpt": str(ckpt),
                "image": str(image),
                "mask": None if mask is None else str(mask),
            }, timeout=300)
        except TrainEnvError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except predict_client.PredictError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not payload.get("ok"):
            raise HTTPException(status_code=400, detail=payload.get("error") or "trace failed")
        payload.pop("ok", None)
        saved_at = _remember_trace(key, {
            "tile_id": tile_id,
            "ckpt": str(ckpt),
            "image_sig": _file_sig(image),
            "mask_sig": _file_sig(mask),
            "ckpt_sig": _file_sig(ckpt),
        }, payload)
        payload["cached"] = False
        payload["saved_at"] = saved_at
        return payload
    finally:
        gpu_lock.release()


BATCH_DIR = CACHE / "batch_preds"
_batch_lock = threading.RLock()
BATCH_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/batch-masks", StaticFiles(directory=BATCH_DIR), name="batch-masks")

BATCH_METRIC_KEYS = (
    "agreement",
    "agreement_species",
    "f1_species",
    "iou_species",
    "precision_species",
    "recall_species",
    "binary_f1",
    "binary_iou",
    "pred_px",
    "label_px",
    "tp_px",
    "fp_px",
    "fn_px",
    "wrong_species_px",
    "valid_px",
    "correct_px",
    "bin_tp",
    "bin_fp",
    "bin_fn",
)


class BatchPredictIn(BaseModel):
    ckpt: str
    tile_id: str | None = None
    tile_ids: list[str] = Field(default_factory=list)
    force: bool = False


def _batch_ids(body):
    """Tile ids from a one-tile call or a chunk, in request order."""
    ids = []
    seen = set()
    raw = list(body.tile_ids)
    if body.tile_id:
        raw.append(body.tile_id)
    for tile_id in raw:
        if tile_id in seen:
            continue
        if len(tile_id) != 16 or any(c not in "0123456789abcdef" for c in tile_id):
            raise HTTPException(status_code=400, detail="tile_id must be 16 hex characters")
        seen.add(tile_id)
        ids.append(tile_id)
    if not ids:
        raise HTTPException(status_code=400, detail="tile_id or tile_ids is required")
    if len(ids) > 32:
        raise HTTPException(status_code=400, detail="at most 32 tiles per request")
    return ids


def _batch_hash(ckpt):
    return hashlib.sha256(_file_sig(ckpt).encode()).hexdigest()[:16]


def _batch_folder(ckpt):
    return BATCH_DIR / _batch_hash(ckpt)


def _load_batch_index(folder):
    path = folder / "index.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_batch_index(folder, index):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "index.tmp"
    tmp.write_text(json.dumps(index))
    os.replace(tmp, folder / "index.json")


def _batch_fresh(item, image, mask, ckpt):
    if not item or not isinstance(item.get("metrics"), dict):
        return False
    if item.get("image_sig") != _file_sig(image):
        return False
    if item.get("mask_sig") != _file_sig(mask):
        return False
    if item.get("ckpt_sig") != _file_sig(ckpt):
        return False
    folder = _batch_folder(ckpt)
    tile_id = item.get("tile_id")
    if not tile_id or not (folder / f"{tile_id}_pred.webp").is_file():
        return False
    if item.get("has_comp") and not (folder / f"{tile_id}_comp.webp").is_file():
        return False
    return True


def _batch_urls(tile_id, digest, has_comp):
    pred = f"/batch-masks/{digest}/{tile_id}_pred.webp"
    comp = f"/batch-masks/{digest}/{tile_id}_comp.webp" if has_comp else None
    return pred, comp


def _png_b64_file(path):
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _saved_from_batch(tile_id, image, mask, ckpt):
    """Single-tile preview payload from a saved batch thumbnail, or None."""
    folder = _batch_folder(ckpt)
    with _batch_lock:
        item = _load_batch_index(folder).get(tile_id)
    if not item or not _batch_fresh({**item, "tile_id": tile_id}, image, mask, ckpt):
        return None
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
    payload = {key: metrics.get(key) for key in BATCH_METRIC_KEYS}
    counts = metrics.get("counts")
    payload["counts"] = counts if isinstance(counts, list) else []
    payload["overlay"] = _png_b64_file(folder / f"{tile_id}_pred.webp")
    comp = folder / f"{tile_id}_comp.webp"
    payload["comparison"] = _png_b64_file(comp) if item.get("has_comp") and comp.is_file() else None
    payload["cached"] = True
    payload["saved_at"] = item.get("saved_at")
    payload["batch_preview"] = True
    return payload


def _score_ratio(num, den):
    if den is None or den <= 0 or num is None:
        return None
    return num / den


def _mean_defined(values):
    nums = [value for value in values if value is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def _f1_of(tp, fp, fn):
    denom = 2 * tp + fp + fn
    if denom <= 0:
        return None
    return 2.0 * tp / denom


def _iou_of(tp, fp, fn):
    denom = tp + fp + fn
    if denom <= 0:
        return None
    return tp / denom


def _precision_of(tp, fp):
    denom = tp + fp
    if denom <= 0:
        return None
    return tp / denom


def _recall_of(tp, fn):
    denom = tp + fn
    if denom <= 0:
        return None
    return tp / denom


def _round_metric(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 6)


def _aggregate_metrics(metrics_rows):
    """Dataset scores from summed per-tile counts, not the mean of tile scores."""
    totals = {
        "valid_px": 0,
        "correct_px": 0,
        "pred_px": 0,
        "label_px": 0,
        "tp_px": 0,
        "fp_px": 0,
        "fn_px": 0,
        "wrong_species_px": 0,
        "bin_tp": 0,
        "bin_fp": 0,
        "bin_fn": 0,
    }
    scored = 0
    by_class = {}
    for metrics in metrics_rows:
        if not isinstance(metrics, dict):
            continue
        if metrics.get("correct_px") is not None and metrics.get("valid_px") is not None:
            scored += 1
            for key in totals:
                value = metrics.get(key)
                if value is not None:
                    totals[key] += int(value)
        elif metrics.get("pred_px") is not None:
            totals["pred_px"] += int(metrics.get("pred_px") or 0)
        for row in metrics.get("counts") or []:
            if not isinstance(row, dict) or row.get("tp") is None:
                continue
            slot = by_class.setdefault(int(row["id"]), {
                "id": int(row["id"]),
                "stats_name": row.get("stats_name") or "",
                "name": row.get("name") or "",
                "color": row.get("color") or "#5d6e74",
                "tp": 0,
                "fp": 0,
                "fn": 0,
            })
            slot["tp"] += int(row.get("tp") or 0)
            slot["fp"] += int(row.get("fp") or 0)
            slot["fn"] += int(row.get("fn") or 0)
    f1s, ious, precs, recs = [], [], [], []
    species = []
    for row in sorted(by_class.values(), key=lambda item: item["id"]):
        f1 = _f1_of(row["tp"], row["fp"], row["fn"])
        iou = _iou_of(row["tp"], row["fp"], row["fn"])
        precision = _precision_of(row["tp"], row["fp"])
        recall = _recall_of(row["tp"], row["fn"])
        if f1 is not None:
            f1s.append(f1)
            ious.append(iou)
        if precision is not None:
            precs.append(precision)
        if recall is not None:
            recs.append(recall)
        species.append({
            **row,
            "f1": _round_metric(f1),
            "iou": _round_metric(iou),
            "precision": _round_metric(precision),
            "recall": _round_metric(recall),
        })
    return {
        "tiles": len(metrics_rows),
        "scored": scored,
        "f1_species": _round_metric(_mean_defined(f1s)),
        "iou_species": _round_metric(_mean_defined(ious)),
        "precision_species": _round_metric(_mean_defined(precs)),
        "recall_species": _round_metric(_mean_defined(recs)),
        "binary_f1": _round_metric(_f1_of(totals["bin_tp"], totals["bin_fp"], totals["bin_fn"])),
        "binary_iou": _round_metric(_iou_of(totals["bin_tp"], totals["bin_fp"], totals["bin_fn"])),
        "agreement": _round_metric(_score_ratio(totals["correct_px"], totals["valid_px"])),
        "agreement_species": _round_metric(_score_ratio(totals["tp_px"], totals["label_px"])),
        **totals,
        "species": species,
    }


def _metrics_from_saved(payload):
    """Full scores stored on a single-tile prediction, when this build wrote them."""
    if not isinstance(payload, dict) or "pred_px" not in payload or not payload.get("overlay"):
        return None
    metrics = {key: payload.get(key) for key in BATCH_METRIC_KEYS}
    counts = payload.get("counts")
    metrics["counts"] = counts if isinstance(counts, list) else []
    return metrics


def _write_webp_bytes(raw, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


def _write_png_thumb(b64, dest):
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        chip = im.convert("RGBA")
        if chip.size != (THUMB_PX, THUMB_PX):
            chip = chip.resize((THUMB_PX, THUMB_PX), Image.Resampling.NEAREST)
        tmp = dest.with_suffix(".part")
        chip.save(tmp, "WEBP", quality=80, method=0)
        os.replace(tmp, dest)


def _batch_item(tile_id, image, mask, ckpt, metrics, has_comp, saved_at):
    return {
        "tile_id": tile_id,
        "ckpt": str(ckpt),
        "image_sig": _file_sig(image),
        "mask_sig": _file_sig(mask),
        "ckpt_sig": _file_sig(ckpt),
        "saved_at": saved_at,
        "has_comp": has_comp,
        "metrics": metrics,
    }


def _store_batch_files(folder, tile_id, pred_webp, comp_webp):
    _write_webp_bytes(base64.b64decode(pred_webp), folder / f"{tile_id}_pred.webp")
    has_comp = bool(comp_webp)
    comp_path = folder / f"{tile_id}_comp.webp"
    if has_comp:
        _write_webp_bytes(base64.b64decode(comp_webp), comp_path)
    else:
        try:
            comp_path.unlink()
        except OSError:
            pass
    return has_comp


def _remember_batch(tile_id, image, mask, ckpt, metrics, pred_webp, comp_webp):
    saved = _remember_batch_many(ckpt, [(tile_id, image, mask, metrics, pred_webp, comp_webp)])
    return saved[0]


def _remember_batch_many(ckpt, rows):
    """Write thumbnails, then the index once for the whole chunk."""
    if not rows:
        return []
    folder = _batch_folder(ckpt)
    folder.mkdir(parents=True, exist_ok=True)
    saved_at = time.time()
    items = []
    for tile_id, image, mask, metrics, pred_webp, comp_webp in rows:
        has_comp = _store_batch_files(folder, tile_id, pred_webp, comp_webp)
        items.append(_batch_item(tile_id, image, mask, ckpt, metrics, has_comp, saved_at))
    with _batch_lock:
        index = _load_batch_index(folder)
        for item in items:
            index[item["tile_id"]] = item
        _write_batch_index(folder, index)
    return items


def _reuse_saved_prediction(tile_id, image, mask, ckpt):
    """Turn a saved single-tile prediction into batch thumbnails, without the GPU.

    Older cache entries have no per-pixel error split, so they are left to be re-run.
    """
    with _pred_lock:
        found = _matching_preds(_load_pred_index(), tile_id, image, mask, ckpt)
    payload = None
    for _saved_at, key in reversed(found):
        candidate = _read_pred(key)
        metrics = _metrics_from_saved(candidate)
        if metrics is not None:
            payload = candidate
            break
    if payload is None:
        return None
    metrics = _metrics_from_saved(payload)
    folder = _batch_folder(ckpt)
    folder.mkdir(parents=True, exist_ok=True)
    _write_png_thumb(payload["overlay"], folder / f"{tile_id}_pred.webp")
    has_comp = bool(payload.get("comparison"))
    comp_path = folder / f"{tile_id}_comp.webp"
    if has_comp:
        _write_png_thumb(payload["comparison"], comp_path)
    else:
        try:
            comp_path.unlink()
        except OSError:
            pass
    saved_at = time.time()
    item = {
        "tile_id": tile_id,
        "ckpt": str(ckpt),
        "image_sig": _file_sig(image),
        "mask_sig": _file_sig(mask),
        "ckpt_sig": _file_sig(ckpt),
        "saved_at": saved_at,
        "has_comp": has_comp,
        "metrics": metrics,
    }
    with _batch_lock:
        index = _load_batch_index(folder)
        index[tile_id] = item
        _write_batch_index(folder, index)
    return item


def _batch_public(tile_id, ckpt, item, cached):
    digest = _batch_hash(ckpt)
    pred, comp = _batch_urls(tile_id, digest, bool(item.get("has_comp")))
    return {
        "tile_id": tile_id,
        "cached": cached,
        "saved_at": item.get("saved_at"),
        "metrics": item.get("metrics"),
        "pred": pred,
        "comp": comp,
    }


@app.get("/api/batch/tiles")
def batch_tiles(
    ckpt: str = Query(min_length=1),
    fold: str = "cv3",
    role: str = "test",
    split: str | None = None,
    site: str | None = None,
    flight: str | None = None,
    year: int | None = None,
    month: int | None = None,
    species: list[str] = Query(default=[]),
    species_op: str = "or",
    stage: list[str] = Query(default=[]),
    labelled: bool = True,
    background_only: bool = False,
    nodata_min: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    nodata_max: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    min_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    max_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    m2_species: str | None = None,
    limit: int | None = Query(default=None, ge=1),
    offset: int = Query(default=0, ge=0),
):
    """Tiles in a catalog filter, joined with saved batch scores for one checkpoint."""
    _require_catalog()
    fold = _fold(fold)
    resolved = _resolve_predict_ckpt(ckpt)
    where, params = _where(
        fold, role, split, site, flight, year, month, species, labelled,
        nodata_min, nodata_max, min_m2, m2_species,
        background_only=background_only, max_m2=max_m2, species_op=species_op,
        stages=stage,
    )
    px_cols = ", ".join(f"{name}_px" for name in SPECIES_NAMES)
    source, source_params = "FROM read_parquet(?) t", [str(TILES_PARQUET)]
    total = _fetch(f"SELECT COUNT(*)::BIGINT AS total {source} {where}", source_params + params)[0]["total"]
    page = ""
    page_params = []
    if limit is not None:
        page = " LIMIT ? OFFSET ?"
        page_params = [limit, offset]
    elif offset:
        page = " OFFSET ?"
        page_params = [offset]
    rows = _fetch(
        f"""
        SELECT tile_id, site_name, flight, site, year, month, acq_date, split,
               {fold}_role AS cv_role, labelled, label_m2, nodata_frac, n_species,
               img_path, mask_path, {px_cols}
        {source}
        {where}
        ORDER BY tile_id
        {page}
        """,
        source_params + params + page_params,
    )
    digest = _batch_hash(resolved)
    folder = _batch_folder(resolved)
    with _batch_lock:
        index = _load_batch_index(folder)
    tiles_out = []
    fresh_metrics = []
    for row in rows:
        brief = _tile_brief(row)
        item = index.get(row["tile_id"])
        image = resolve_data_path(row["img_path"])
        mask = resolve_data_path(row["mask_path"]) if row.get("mask_path") else None
        if item and _batch_fresh({**item, "tile_id": row["tile_id"]}, image, mask, resolved):
            pred, comp = _batch_urls(row["tile_id"], digest, bool(item.get("has_comp")))
            brief["metrics"] = item.get("metrics")
            brief["pred"] = pred
            brief["comp"] = comp
            brief["saved_at"] = item.get("saved_at")
            fresh_metrics.append(item.get("metrics"))
        else:
            brief["metrics"] = None
            brief["pred"] = None
            brief["comp"] = None
            brief["saved_at"] = None
        tiles_out.append(brief)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "truncated": limit is not None and offset + len(rows) < total,
        "predicted": len(fresh_metrics),
        "ckpt": str(resolved),
        "digest": digest,
        "summary": _aggregate_metrics(fresh_metrics),
        "tiles": tiles_out,
    }


def _resolve_predict_ckpt(ckpt_path):
    try:
        return predict_client.resolve_checkpoint(ckpt_path)
    except predict_client.PredictError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/batch/predict")
def batch_predict(body: BatchPredictIn):
    """Score a chunk of tiles. Saved results skip the GPU. One forward covers the rest."""
    ids = _batch_ids(body)
    resolved_rows = []
    ckpt = None
    for tile_id in ids:
        image, mask, resolved = _resolve_predict(tile_id, body.ckpt)
        ckpt = resolved
        resolved_rows.append((tile_id, image, mask))
    folder = _batch_folder(ckpt)
    cached = {}
    misses = []
    if not body.force:
        with _batch_lock:
            index = _load_batch_index(folder)
        for tile_id, image, mask in resolved_rows:
            item = index.get(tile_id)
            if item and _batch_fresh({**item, "tile_id": tile_id}, image, mask, ckpt):
                cached[tile_id] = _batch_public(tile_id, ckpt, item, cached=True)
                continue
            reused = _reuse_saved_prediction(tile_id, image, mask, ckpt)
            if reused is not None:
                cached[tile_id] = _batch_public(tile_id, ckpt, reused, cached=True)
                continue
            misses.append((tile_id, image, mask))
    else:
        misses = list(resolved_rows)
    fresh = {}
    if misses:
        if train_jobs.training_active():
            raise HTTPException(status_code=409, detail="A training job is using the GPU.")
        if not gpu_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="The GPU is busy.")
        try:
            if train_jobs.training_active():
                raise HTTPException(status_code=409, detail="A training job is using the GPU.")
            try:
                payload = predict_client.request({
                    "cmd": "predict_batch",
                    "ckpt": str(ckpt),
                    "tiles": [
                        {"image": str(image), "mask": None if mask is None else str(mask)}
                        for _tile_id, image, mask in misses
                    ],
                }, timeout=600)
            except TrainEnvError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except predict_client.PredictError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            if not payload.get("ok"):
                raise HTTPException(status_code=400, detail=payload.get("error") or "prediction failed")
            results = payload.get("results")
            if not isinstance(results, list) or len(results) != len(misses):
                raise HTTPException(status_code=500, detail="prediction returned no scores")
            to_save = []
            for (tile_id, image, mask), result in zip(misses, results):
                if not isinstance(result, dict) or not result.get("ok"):
                    message = "prediction failed"
                    if isinstance(result, dict) and result.get("error"):
                        message = str(result["error"])
                    fresh[tile_id] = {"tile_id": tile_id, "error": message}
                    continue
                metrics = result.get("metrics")
                pred_webp = result.get("pred_webp")
                if not isinstance(metrics, dict) or not pred_webp:
                    fresh[tile_id] = {"tile_id": tile_id, "error": "prediction returned no scores"}
                    continue
                to_save.append((tile_id, image, mask, metrics, pred_webp, result.get("comp_webp")))
            for item in _remember_batch_many(ckpt, to_save):
                fresh[item["tile_id"]] = _batch_public(item["tile_id"], ckpt, item, cached=False)
        finally:
            gpu_lock.release()
    ordered = []
    for tile_id, _image, _mask in resolved_rows:
        ordered.append(
            cached.get(tile_id)
            or fresh.get(tile_id)
            or {"tile_id": tile_id, "error": "prediction failed"}
        )
    single = body.tile_id and not body.tile_ids
    if single:
        one = ordered[0]
        if one.get("error"):
            raise HTTPException(status_code=400, detail=one["error"])
        return one
    return {"tiles": ordered}


@app.delete("/api/batch/cache")
def clear_batch_cache(ckpt: str | None = None):
    """Delete saved batch predictions for one checkpoint, or for every checkpoint."""
    if ckpt:
        resolved = _resolve_predict_ckpt(ckpt)
        folder = _batch_folder(resolved)
        with _batch_lock:
            shutil.rmtree(folder, ignore_errors=True)
        return {"ok": True, "ckpt": str(resolved)}
    with _batch_lock:
        shutil.rmtree(BATCH_DIR, ignore_errors=True)
        BATCH_DIR.mkdir(parents=True, exist_ok=True)
    return {"ok": True, "ckpt": None}


@app.get("/api/gpu")
def gpu():
    """Utilization, memory, and compute processes from nvidia-smi."""
    return train_jobs.gpu_status()


@app.get("/api/train/options")
def train_options():
    """Data and model configs the training form is allowed to start."""
    return train_jobs.train_options()


class FinetuneIn(BaseModel):
    """Fine-tune controls from the Few-shot tab. Omitted fields keep configs/train.yaml."""

    head_from: str | None = None
    head_lr_mult: float | None = None
    novel_fraction: float | None = None


class NovelIn(BaseModel):
    species: str
    flight: str = ""
    schedule: str = "two_stage"
    test: str = "flights"
    sweep: bool = False
    base_exp: str = ""
    ft_epochs: int | None = None
    ft_lr: float | None = None
    exclude: list[str] = Field(default_factory=list)
    place: dict[str, str] = Field(default_factory=dict)
    finetune: FinetuneIn | None = None


class JobIn(BaseModel):
    data: str
    model: str
    seed: int = 42
    max_epochs: int = 50
    check_val_every_n_epoch: int = 1
    lr: float = 0.0001
    batch_size_train: int = 8
    batch_size_val: int = 2
    precision: str = "bf16-mixed"
    logger: str = "wandb"
    exp_name: str = ""
    run_test: bool = False
    few_shot_k: int | None = None
    few_shot_bg_k: int | None = None
    few_shot_mode: str | None = None
    few_shot_species: list[str] | None = None
    train_site: list[str] | str | None = None
    train_stages: list[str] | None = None
    val_few_shot_k: int | None = None
    val_few_shot_bg_k: int | None = None
    val_few_shot_mode: str | None = None
    overrides: list[str] = Field(default_factory=list)
    novel: NovelIn | None = None


@app.post("/api/jobs")
def create_job(body: JobIn):
    """Append a training job. The queue starts it in tmux when the GPU is free."""
    try:
        return train_jobs.enqueue(body.model_dump())
    except train_jobs.JobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs")
def get_jobs():
    return train_jobs.list_jobs()


class ClearJobsIn(BaseModel):
    waiting: bool = False
    finished: bool = False


@app.post("/api/jobs/clear")
def clear_jobs(body: ClearJobsIn):
    """Cancel waiting jobs and hide finished ones. A running job is left alone."""
    try:
        return train_jobs.clear_jobs(waiting=body.waiting, finished=body.finished)
    except train_jobs.JobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    try:
        return train_jobs.cancel(job_id)
    except train_jobs.JobError as exc:
        status = 404 if "unknown" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/hide")
def hide_job(job_id: str):
    try:
        return train_jobs.hide(job_id)
    except train_jobs.JobError as exc:
        status = 404 if "unknown" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


class FewShotIn(BaseModel):
    """Settings for the plan diagram. Training fields match the run form."""

    species: str
    flight: str = ""
    schedule: str = "two_stage"
    test: str = "flights"
    sweep: bool = False
    data: str
    model: str
    seed: int = 42
    max_epochs: int = 30
    ft_epochs: int | None = 10
    lr: float = 0.0001
    ft_lr: float | None = None
    batch_size_train: int = 8
    precision: str = "bf16-mixed"
    check_val_every_n_epoch: int = 10
    base_exp: str = ""
    exclude: list[str] = Field(default_factory=list)
    place: dict[str, str] = Field(default_factory=dict)


@app.post("/api/fewshot/plan")
def fewshot_plan(body: FewShotIn):
    """Flights, roles, and settings for the diagram, before a run is queued."""
    import novel_plan

    try:
        plan = novel_plan.build_plan(body.model_dump())
    except novel_plan.PlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body.schedule == "two_stage":
        plan["bases"] = novel_plan.base_runs(body.species)
        plan["base_exp"] = novel_plan.resolve_base(
            body.species, body.data, body.model, body.seed, body.base_exp,
        )
    else:
        plan["bases"] = []
        plan["base_exp"] = ""
    return plan


@app.post("/api/fewshot/roles")
def fewshot_roles(body: FewShotIn, folder: str = ""):
    """Tile roles on one flight, for the map."""
    import novel_plan

    if not folder:
        raise HTTPException(status_code=400, detail="folder is required")
    try:
        return novel_plan.flight_tile_roles(body.model_dump(), folder)
    except novel_plan.PlanError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/fewshot/state/{job_id}")
def fewshot_state(job_id: str):
    """Plan plus live epoch and scores for a queued few-shot job."""
    try:
        return train_jobs.fewshot_state(job_id)
    except train_jobs.JobError as exc:
        status = 404 if "unknown" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/log")
def job_log(job_id: str, offset: int = 0, tail: int = 0):
    try:
        return train_jobs.read_log(job_id, offset, tail or None)
    except train_jobs.JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _wandb_disk_load():
    """Last successful W&B body written under explorer/cache."""
    if not WANDB_CACHE_FILE.is_file():
        return None, 0.0
    try:
        mtime = WANDB_CACHE_FILE.stat().st_mtime
        body = json.loads(WANDB_CACHE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return None, 0.0
    if not isinstance(body, dict):
        return None, 0.0
    return body, mtime


def _wandb_disk_save(body):
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = WANDB_CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(body))
        tmp.replace(WANDB_CACHE_FILE)
    except OSError:
        pass


def _wandb_response(local, remote=None, refreshing=False):
    """Local scores first. Remote fills missing keys when present."""
    if remote is None:
        body = {
            "available": bool(local.get("runs")),
            "detail": local.get("detail") or "",
            "project": local.get("project") or "ai4good-neophytes",
            "runs": list(local.get("runs") or []),
        }
    else:
        body = wandb_query.merge_payloads(local, remote)
    out = dict(body)
    out["refreshing"] = bool(refreshing)
    if out.get("runs"):
        out["available"] = True
    return out


def _wandb_refresh_worker():
    """Fetch W&B once, then stamp the cache after the fetch finishes."""
    try:
        try:
            remote = wandb_query.fetch()
        except TrainEnvError as exc:
            remote = {
                "available": False,
                "detail": str(exc),
                "project": "ai4good-neophytes",
                "runs": [],
            }
        local = wandb_query.local_payload()
        merged = wandb_query.merge_payloads(local, remote)
        if remote.get("available") and remote.get("runs"):
            _wandb_disk_save(remote)
        with _wandb_lock:
            _wandb_cache["body"] = merged
            # TTL starts when the fetch finishes, not when it was requested.
            _wandb_cache["until"] = time.time() + (
                WANDB_CACHE_TTL if remote.get("available") else 10
            )
    finally:
        with _wandb_lock:
            _wandb_cache["refreshing"] = False
            _wandb_cache["thread"] = None


def _wandb_start_refresh():
    """One background W&B fetch. A second caller waits for that thread."""
    with _wandb_lock:
        if _wandb_cache["refreshing"]:
            return
        _wandb_cache["refreshing"] = True
        thread = threading.Thread(
            target=_wandb_refresh_worker,
            name="wandb-refresh",
            daemon=True,
        )
        _wandb_cache["thread"] = thread
        thread.start()


@app.get("/api/wandb/runs")
def wandb_runs(refresh: bool = False):
    """Local F1 scores right away. W&B refreshes in the background."""
    local = wandb_query.local_payload()
    now = time.time()
    with _wandb_lock:
        cached = _wandb_cache["body"]
        until = _wandb_cache["until"]
        refreshing = _wandb_cache["refreshing"]
    if cached is None:
        disk, mtime = _wandb_disk_load()
        if disk is not None:
            cached = wandb_query.merge_payloads(local, disk)
            with _wandb_lock:
                if _wandb_cache["body"] is None:
                    _wandb_cache["body"] = cached
                    _wandb_cache["until"] = mtime + WANDB_CACHE_TTL
                    until = _wandb_cache["until"]
    stale = cached is None or now >= until
    if refresh or stale:
        _wandb_start_refresh()
        with _wandb_lock:
            refreshing = _wandb_cache["refreshing"]
            cached = _wandb_cache["body"] or cached
    if cached is not None:
        return _wandb_response(local, cached, refreshing=refreshing)
    return _wandb_response(local, refreshing=refreshing)


RUN_TILES_DIR = CACHE / "run_tiles"
_run_tile_guard = threading.Lock()
_run_tile_locks = {}


def _run_dir(exp):
    if not exp or "/" in exp or "\\" in exp or exp in {".", ".."}:
        raise HTTPException(status_code=400, detail="invalid run")
    path = (LOG_DIR / exp).resolve()
    if path.parent != LOG_DIR.resolve() or not path.is_dir():
        raise HTTPException(status_code=404, detail="run not found")
    return path


def _run_tile_lock(exp):
    with _run_tile_guard:
        lock = _run_tile_locks.get(exp)
        if lock is None:
            lock = threading.Lock()
            _run_tile_locks[exp] = lock
        return lock


def _site_covers(site_name, flight, keys):
    """True when a train_site key keeps this flight. An empty key list keeps every site."""
    if not keys:
        return True
    flight_key = f"{site_name}_{flight}" if flight else site_name
    return site_name in keys or flight_key in keys


def _lookup_tiles(ids):
    if not ids:
        return {}
    rows = _fetch(
        """
        SELECT tile_id, labelled, site_name, CAST(flight AS VARCHAR) AS flight
        FROM read_parquet(?)
        WHERE tile_id IN (SELECT * FROM UNNEST(?))
        """,
        [str(TILES_PARQUET), list(ids)],
    )
    return {row["tile_id"]: row for row in rows}


def _counts_by_site(groups, lookup):
    out = {}
    for name, ids in groups.items():
        for tid in ids:
            row = lookup.get(tid)
            if row is None:
                continue
            bucket = out.setdefault(
                row["site_name"], {"train_labelled": 0, "train_bg": 0, "val": 0}
            )
            bucket[name] += 1
    return out


def _counts_by_flight(groups, lookup):
    """Per flight: how many tiles the run trained on and validated on."""
    out = {}
    for name, ids in groups.items():
        for tid in ids:
            row = lookup.get(tid)
            if row is None:
                continue
            key = (row["site_name"], row["flight"] or "")
            bucket = out.setdefault(key, {
                "site": row["site_name"],
                "flight": row["flight"] or "",
                "train_labelled": 0,
                "train_bg": 0,
                "val": 0,
            })
            bucket[name] += 1
    return sorted(out.values(), key=lambda item: (item["site"], item["flight"]))


def _pool_unused(fold, keys, used_ids):
    """Train-role tiles of the run's sites that the few-shot pick left out."""
    if fold not in FOLDS:
        return None
    rows = _fetch(
        f"""
        SELECT tile_id, site_name, CAST(flight AS VARCHAR) AS flight
        FROM read_parquet(?)
        WHERE {fold}_role = 'train'
        """,
        [str(TILES_PARQUET)],
    )
    used = set(used_ids)
    key_set = set(keys)
    count = 0
    for row in rows:
        if row["tile_id"] in used:
            continue
        if _site_covers(row["site_name"], row["flight"] or "", key_set):
            count += 1
    return count


def _assemble_run_tiles(payload):
    train_ids = [tile_id(path) for path in payload["train"]]
    val_ids = [tile_id(path) for path in payload["val"]]
    lookup = _lookup_tiles(train_ids + val_ids)
    train_labelled = []
    train_bg = []
    for tid in train_ids:
        row = lookup.get(tid)
        if row is not None and row["labelled"]:
            train_labelled.append(tid)
        else:
            train_bg.append(tid)
    keys = list(payload.get("train_site") or [])
    fold = run_tiles.fold_of(payload.get("data_name"))
    return {
        "exp_name": payload["exp_name"],
        "fold": fold,
        "seed": payload.get("seed"),
        "train_site": keys,
        "few_shot_k": payload.get("few_shot_k"),
        "few_shot_bg_k": payload.get("few_shot_bg_k"),
        "few_shot_mode": payload.get("few_shot_mode"),
        "data_name": payload.get("data_name"),
        "source": "rebuilt from config and seed",
        "train_labelled": train_labelled,
        "train_bg": train_bg,
        "val": val_ids,
        "totals": {
            "train_labelled": len(train_labelled),
            "train_bg": len(train_bg),
            "val": len(val_ids),
            "pool_unused": _pool_unused(fold, keys, train_ids),
        },
        "by_site": _counts_by_site(
            {"train_labelled": train_labelled, "train_bg": train_bg, "val": val_ids},
            lookup,
        ),
        "by_flight": _counts_by_flight(
            {"train_labelled": train_labelled, "train_bg": train_bg, "val": val_ids},
            lookup,
        ),
    }


def _with_flights(body):
    """Fill by_flight on a cached body. The tile ids are already there, so this does not replay training."""
    if body.get("by_flight"):
        return body, False
    groups = {
        "train_labelled": body.get("train_labelled") or [],
        "train_bg": body.get("train_bg") or [],
        "val": body.get("val") or [],
    }
    lookup = _lookup_tiles(groups["train_labelled"] + groups["train_bg"] + groups["val"])
    updated = dict(body)
    updated["by_flight"] = _counts_by_flight(groups, lookup)
    return updated, True


def _write_run_cache(cache, body):
    RUN_TILES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(body))
    tmp.replace(cache)


@app.get("/api/runs/tile-sets")
def run_tile_sets():
    """Training runs the map can color. Reads saved configs only."""
    return {"runs": run_tiles.list_runs()}


@app.get("/api/runs/{exp}/tiles")
def run_tile_list(exp: str):
    """Tiles one run trained on and validated on. The first call rebuilds them."""
    _run_dir(exp)
    _require_catalog()
    cache = RUN_TILES_DIR / f"{exp}.json"
    if cache.is_file():
        body, changed = _with_flights(json.loads(cache.read_text()))
        if changed:
            _write_run_cache(cache, body)
        return body
    with _run_tile_lock(exp):
        if cache.is_file():
            body, changed = _with_flights(json.loads(cache.read_text()))
            if changed:
                _write_run_cache(cache, body)
            return body
        try:
            payload = run_tiles.fetch(exp)
        except TrainEnvError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if not payload.get("ok"):
            raise HTTPException(
                status_code=500, detail=payload.get("detail") or "tile rebuild failed"
            )
        body = _assemble_run_tiles(payload)
        _write_run_cache(cache, body)
        return body


@app.get("/api/stats")
def stats(
    fold: str = "cv3",
    role: str = "train",
    split: str | None = None,
    site: str | None = None,
    flight: str | None = None,
    year: int | None = None,
    month: int | None = None,
    species: list[str] = Query(default=[]),
    species_op: str = "or",
    stage: list[str] = Query(default=[]),
    labelled: bool = False,
    background_only: bool = False,
    nodata_min: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    nodata_max: float | None = Query(default=None, ge=NODATA_MIN, le=NODATA_MAX),
    min_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    max_m2: float | None = Query(default=None, ge=M2_MIN, le=M2_MAX),
    m2_species: str | None = None,
):
    _require_catalog()
    fold = _fold(fold)
    common = dict(
        fold=fold, split=split, site=site, flight=flight, year=year, month=month,
        species=species, species_op=species_op, labelled=labelled, background_only=background_only,
        nodata_min=nodata_min, nodata_max=nodata_max,
        min_m2=min_m2, max_m2=max_m2, m2_species=m2_species, stages=stage,
    )
    where, params = _where(role=role, include_role=True, **common)
    where_roles, params_roles = _where(role=role, include_role=False, **common)
    source, source_params = "FROM read_parquet(?) t", [str(TILES_PARQUET)]

    totals = _fetch(
        f"""
        SELECT COUNT(*)::BIGINT AS total,
               COALESCE(SUM(CASE WHEN labelled THEN 1 ELSE 0 END), 0)::BIGINT AS labelled
        {source} {where}
        """,
        source_params + params,
    )[0]

    species_exprs = []
    for name in SPECIES_NAMES:
        species_exprs.append(f"COALESCE(SUM(CASE WHEN {name}_px > 0 THEN 1 ELSE 0 END), 0)::BIGINT AS {name}_tiles")
        species_exprs.append(f"COALESCE(SUM({name}_m2), 0)::DOUBLE AS {name}_m2")
        for phase in PHASES:
            species_exprs.append(
                f"COALESCE(SUM({phase}_{name}_m2), 0)::DOUBLE AS {phase}_{name}_m2"
            )
    species_exprs.append("COALESCE(SUM(background_m2), 0)::DOUBLE AS background_m2")
    wide = _fetch(
        f"SELECT {', '.join(species_exprs)} {source} {where}",
        source_params + params,
    )[0]

    by_site = _fetch(
        f"""
        SELECT site_name,
               COUNT(*)::BIGINT AS tiles,
               COALESCE(SUM(CASE WHEN labelled THEN 1 ELSE 0 END), 0)::BIGINT AS labelled
        {source} {where}
        GROUP BY 1
        ORDER BY tiles DESC, site_name
        """,
        source_params + params,
    )
    by_month = _fetch(
        f"""
        SELECT year, month,
               COUNT(*)::BIGINT AS tiles,
               COALESCE(SUM(CASE WHEN labelled THEN 1 ELSE 0 END), 0)::BIGINT AS labelled
        {source} {where}
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
        source_params + params,
    )
    nodata_exprs = [
        "COALESCE(SUM(CASE WHEN nodata_frac < 0.01 THEN 1 ELSE 0 END), 0)::BIGINT AS lt_1",
        "COALESCE(SUM(CASE WHEN nodata_frac >= 0.01 AND nodata_frac < 0.05 THEN 1 ELSE 0 END), 0)::BIGINT AS p1_5",
        "COALESCE(SUM(CASE WHEN nodata_frac >= 0.05 AND nodata_frac < 0.10 THEN 1 ELSE 0 END), 0)::BIGINT AS p5_10",
        "COALESCE(SUM(CASE WHEN nodata_frac >= 0.10 AND nodata_frac < 0.25 THEN 1 ELSE 0 END), 0)::BIGINT AS p10_25",
        "COALESCE(SUM(CASE WHEN nodata_frac >= 0.25 AND nodata_frac < 0.50 THEN 1 ELSE 0 END), 0)::BIGINT AS p25_50",
        "COALESCE(SUM(CASE WHEN nodata_frac >= 0.50 THEN 1 ELSE 0 END), 0)::BIGINT AS ge_50",
    ]
    nodata_row = _fetch(
        f"SELECT {', '.join(nodata_exprs)} {source} {where}",
        source_params + params,
    )[0]
    by_role_rows = _fetch(
        f"""
        SELECT {fold}_role AS role, COUNT(*)::BIGINT AS tiles
        {source} {where_roles}
        GROUP BY 1
        """,
        source_params + params_roles,
    )
    by_role = {role_name: 0 for role_name in ROLES}
    for row in by_role_rows:
        by_role[row["role"]] = row["tiles"]

    return {
        "total": totals["total"],
        "labelled": totals["labelled"],
        "background_only": totals["total"] - totals["labelled"],
        "background_m2": wide["background_m2"],
        "by_role": by_role,
        "species": [
            {
                "stats_name": spec["stats_name"],
                "name": spec["name"],
                "color": spec["color"],
                "tiles": wide[f"{spec['stats_name']}_tiles"],
                "m2": wide[f"{spec['stats_name']}_m2"],
                "phases": [
                    {
                        "phase": phase,
                        "label": PHASE_LABELS[phase],
                        "color": PHASE_COLORS[phase],
                        "m2": wide[f"{phase}_{spec['stats_name']}_m2"],
                    }
                    for phase in PHASES
                ],
            }
            for spec in SPECIES
        ],
        "by_site": by_site,
        "by_month": by_month,
        "nodata": [{"id": key, "label": label, "tiles": nodata_row[key]} for key, label in NODATA_BINS],
    }


MOSAICS_DIR = CACHE / "mosaics"
OVERVIEW_PX = 40
SHEET_TILES = 8
SHEET_PAD = 16
_overview_lock = threading.Lock()
_layout_lock = threading.Lock()
_layout_cache = {}
_sheet_locks_guard = threading.Lock()
_sheet_locks = {}


def _flight_key(site, flight):
    if not site or not flight or "/" in site or "/" in flight or ".." in site or ".." in flight:
        raise HTTPException(status_code=400, detail="invalid site or flight")
    return site, flight


def _place_flight(site, flight, fold):
    """One flight, every folder, on the grid it was cut from."""
    _require_catalog()
    fold = _fold(fold)
    site, flight = _flight_key(site, flight)
    if not GRID_PARQUET.is_file():
        raise HTTPException(status_code=503, detail="Grid missing. Run explorer/build_grid.py.")
    rows = _fetch(
        f"""
        SELECT t.tile_id, t.labelled, t.split, t.acq_date, t.{fold}_role AS cv_role,
               g.origin_x, g.origin_y, g.gsd_m
        FROM read_parquet(?) t
        JOIN read_parquet(?) g USING (tile_id)
        WHERE t.site_name = ? AND t.flight = ?
        """,
        [str(TILES_PARQUET), str(GRID_PARQUET), site, flight],
    )
    if not rows:
        raise HTTPException(status_code=404, detail="No tiles for that flight")
    step = 2048.0 * sorted(row["gsd_m"] for row in rows)[len(rows) // 2]
    min_x = min(row["origin_x"] for row in rows)
    max_y = max(row["origin_y"] for row in rows)
    placed = []
    for row in rows:
        placed.append({
            "tile_id": row["tile_id"],
            "col": int(round((row["origin_x"] - min_x) / step)),
            "row": int(round((max_y - row["origin_y"]) / step)),
            "labelled": row["labelled"],
            "split": row["split"],
            "cv_role": row["cv_role"],
            "thumb": f"/thumbs/{row['tile_id']}.webp",
            "mask": f"/masks/{row['tile_id']}.webp",
        })
    return {
        "site": site,
        "flight": flight,
        "acq_date": rows[0]["acq_date"],
        "ncols": max(item["col"] for item in placed) + 1,
        "nrows": max(item["row"] for item in placed) + 1,
        "sheet": SHEET_TILES,
        "thumb_px": THUMB_PX,
        "sheet_pad": SHEET_PAD,
        "tiles": placed,
    }


def _overview_paths(site, flight):
    return (
        MOSAICS_DIR / f"{site}_{flight}.webp",
        MOSAICS_DIR / f"{site}_{flight}_mask.webp",
    )


def _ensure_overview(site, flight):
    rgb_path, mask_path = _overview_paths(site, flight)
    with _overview_lock:
        if rgb_path.is_file() and mask_path.is_file():
            return rgb_path, mask_path
        placed = _place_flight(site, flight, "cv3")
        MOSAICS_DIR.mkdir(parents=True, exist_ok=True)
        width = placed["ncols"] * OVERVIEW_PX
        height = placed["nrows"] * OVERVIEW_PX
        rgb = Image.new("RGB", (width, height), EMPTY_RGB)
        mask = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        for tile in placed["tiles"]:
            box = (tile["col"] * OVERVIEW_PX, tile["row"] * OVERVIEW_PX)
            thumb = THUMBS_DIR / f"{tile['tile_id']}.webp"
            if thumb.is_file():
                with Image.open(thumb) as im:
                    rgb.paste(im.convert("RGB").resize((OVERVIEW_PX, OVERVIEW_PX), Image.Resampling.BOX), box)
            mask_file = MASKS_DIR / f"{tile['tile_id']}.webp"
            if mask_file.is_file():
                with Image.open(mask_file) as im:
                    chip = im.convert("RGBA").resize((OVERVIEW_PX, OVERVIEW_PX), Image.Resampling.NEAREST)
                    mask.paste(chip, box, chip)
        rgb.save(rgb_path, "WEBP", quality=75)
        mask.save(mask_path, "WEBP", quality=75)
        return rgb_path, mask_path


@app.get("/api/mosaic")
def mosaic(site: str, flight: str, fold: str = "cv3"):
    """Tiles of one flight, placed on the orthophoto grid they were cut from."""
    return _place_flight(site, flight, fold)


@app.get("/api/mosaic/{site}/{flight}/overview.webp")
def mosaic_overview(site: str, flight: str):
    rgb_path, _mask_path = _ensure_overview(site, flight)
    return FileResponse(rgb_path, media_type="image/webp")


@app.get("/api/mosaic/{site}/{flight}/overview-mask.webp")
def mosaic_overview_mask(site: str, flight: str):
    _rgb_path, mask_path = _ensure_overview(site, flight)
    return FileResponse(mask_path, media_type="image/webp")


def _flight_layout(site, flight):
    key = (site, flight)
    with _layout_lock:
        hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    placed = _place_flight(site, flight, "cv3")
    with _layout_lock:
        _layout_cache[key] = placed
    return placed


def _sheet_lock(key):
    with _sheet_locks_guard:
        lock = _sheet_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _sheet_locks[key] = lock
        return lock


def _fit_chip(path, resample):
    with Image.open(path) as im:
        chip = im.convert("RGBA")
        if chip.size != (THUMB_PX, THUMB_PX):
            chip = chip.resize((THUMB_PX, THUMB_PX), resample)
        return chip


def _ensure_sheet(site, flight, cc, cr):
    """One WebP for an 8×8 block: photo on top, class mask below, with a pad between them."""
    site, flight = _flight_key(site, flight)
    if cc < 0 or cr < 0:
        raise HTTPException(status_code=404, detail="sheet out of range")
    path = MOSAICS_DIR / "sheets" / f"{site}_{flight}_{cc}_{cr}.webp"
    with _sheet_lock((site, flight, cc, cr)):
        if path.is_file():
            return path
        placed = _flight_layout(site, flight)
        col0 = cc * SHEET_TILES
        row0 = cr * SHEET_TILES
        if col0 >= placed["ncols"] or row0 >= placed["nrows"]:
            raise HTTPException(status_code=404, detail="sheet out of range")
        cols = min(SHEET_TILES, placed["ncols"] - col0)
        rows = min(SHEET_TILES, placed["nrows"] - row0)
        tiles = [
            tile
            for tile in placed["tiles"]
            if col0 <= tile["col"] < col0 + cols and row0 <= tile["row"] < row0 + rows
        ]
        if not tiles:
            raise HTTPException(status_code=404, detail="empty sheet")
        photo_h = rows * THUMB_PX
        image = Image.new("RGBA", (cols * THUMB_PX, photo_h * 2 + SHEET_PAD), (0, 0, 0, 0))
        image.paste(Image.new("RGBA", (cols * THUMB_PX, photo_h), (*EMPTY_RGB, 255)), (0, 0))
        for tile in tiles:
            box_x = (tile["col"] - col0) * THUMB_PX
            box_y = (tile["row"] - row0) * THUMB_PX
            thumb = THUMBS_DIR / f"{tile['tile_id']}.webp"
            if thumb.is_file():
                image.paste(_fit_chip(thumb, Image.Resampling.BOX), (box_x, box_y))
            mask = MASKS_DIR / f"{tile['tile_id']}.webp"
            if mask.is_file():
                chip = _fit_chip(mask, Image.Resampling.NEAREST)
                image.paste(chip, (box_x, box_y + photo_h + SHEET_PAD), chip)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        image.save(tmp, "WEBP", quality=80, method=0)
        tmp.replace(path)
        return path


@app.get("/api/mosaic/{site}/{flight}/sheet/{cc}/{cr}/image.webp")
def mosaic_sheet(site: str, flight: str, cc: int, cr: int):
    path = _ensure_sheet(site, flight, cc, cr)
    return FileResponse(
        path,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )
