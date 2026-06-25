#!/usr/bin/env python3
"""Patch extraction pipeline for multi-event SAR flood dataset.

Slices event rasters (4-band input stack + label) into 256×256 NPZ patches,
spatially splits by district into train/val/test, subsamples background patches,
and writes per-event band statistics and a metadata manifest CSV.

Usage
-----
    python patch_extraction_pipeline.py                    # all events
    python patch_extraction_pipeline.py --event sumatra_aceh
    python patch_extraction_pipeline.py --output-dir ./my_patches
"""

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from shapely.geometry import Point


# ── Configuration ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
LABELS_DIR = ROOT / "labels"
GEOBOUNDARIES_PATH = (
    ROOT / "geoBoundaries-IDN-ADM2-all" / "geoBoundaries-IDN-ADM2.geojson"
)

PATCH_SIZE = 256
NODATA_UINT8 = 255
NODATA_FLOAT = -9999.0
FLOOD_THRESHOLD = 0.001          # ≥0.1% flood pixels → flood patch
NODATA_DISCARD_THRESHOLD = 0.50  # >50% nodata → discard
BG_KEEP_RATIO = 0.25             # keep 25% of background patches
TRAIN_RATIO = 0.80               # ~80% train, ~20% val by area
SEED = 42

EVENTS = [
    {"id": "sumatra_aceh",       "role": "train", "crs": "EPSG:32647"},
    {"id": "sumatra_north",      "role": "train", "crs": "EPSG:32647"},
    {"id": "sumatra_west",       "role": "train", "crs": "EPSG:32747"},
    {"id": "south_kalimantan",   "role": "test",  "crs": "EPSG:32750"},
    {"id": "jakarta_metro_2020", "role": "train", "crs": "EPSG:32748"},
]


# ── Phase 1: Grid, filter, and assign districts ─────────────────────────
def build_patch_grid(event_id, label_path, transform, crs, districts_gdf):
    """Tile label into 256×256 patches, filter, and assign districts.

    Returns a list of patch dicts with metadata (no raster data yet).
    """
    with rasterio.open(label_path) as src:
        label = src.read(1)

    h, w = label.shape
    ny, nx = h // PATCH_SIZE, w // PATCH_SIZE
    print(f"  Grid: {ny}×{nx} = {ny * nx} patches "
          f"(discarding {h % PATCH_SIZE}px bottom, {w % PATCH_SIZE}px right)")

    districts_utm = districts_gdf.to_crs(crs)

    patches = []
    for iy in range(ny):
        for ix in range(nx):
            y0 = iy * PATCH_SIZE
            x0 = ix * PATCH_SIZE
            lp = label[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]

            n_pixels = PATCH_SIZE * PATCH_SIZE
            nodata_count = int(np.sum(lp == NODATA_UINT8))
            nodata_pct = nodata_count / n_pixels

            if nodata_pct > NODATA_DISCARD_THRESHOLD:
                continue

            valid_mask = (lp != NODATA_UINT8) & (lp != 2)  # exclude perm water
            valid_count = int(valid_mask.sum())
            if valid_count == 0:
                flood_pct = 0.0
            else:
                flood_pct = float(np.sum(lp[valid_mask] == 1)) / valid_count

            patch_class = "flood" if flood_pct >= FLOOD_THRESHOLD else "background"

            # Patch center in UTM
            cx_utm = transform.c + (x0 + PATCH_SIZE / 2) * transform.a
            cy_utm = transform.f + (y0 + PATCH_SIZE / 2) * transform.e
            center_pt = Point(cx_utm, cy_utm)

            # Point-in-polygon for district
            district_name = "unknown"
            hits = districts_utm[districts_utm.geometry.contains(center_pt)]
            if len(hits) > 0:
                district_name = hits.iloc[0]["shapeName"]

            patches.append({
                "event": event_id,
                "row": iy,
                "col": ix,
                "y0": y0,
                "x0": x0,
                "nodata_pct": round(nodata_pct, 6),
                "flood_pct": round(flood_pct, 6),
                "patch_class": patch_class,
                "district": district_name,
            })

    n_flood = sum(1 for p in patches if p["patch_class"] == "flood")
    print(f"  After filtering: {len(patches)} patches "
          f"({n_flood} flood, {len(patches) - n_flood} background)")
    return patches


# ── Phase 2: Spatial train/val split ─────────────────────────────────────
def assign_spatial_split(patches):
    """Assign train/val/test split.

    Test patches (south_kalimantan) are already tagged by event role.
    Train/val are split by district using a greedy flood-balanced approach.
    """
    # Separate test patches
    test_patches = [p for p in patches if p.get("_role") == "test"]
    trainval_patches = [p for p in patches if p.get("_role") == "train"]

    for p in test_patches:
        p["split"] = "test"

    if not trainval_patches:
        return test_patches

    # Group by district
    district_stats = {}
    for p in trainval_patches:
        d = p["district"]
        if d not in district_stats:
            district_stats[d] = {"count": 0, "flood_count": 0}
        district_stats[d]["count"] += 1
        if p["patch_class"] == "flood":
            district_stats[d]["flood_count"] += 1

    for d in district_stats:
        s = district_stats[d]
        s["flood_ratio"] = s["flood_count"] / s["count"] if s["count"] > 0 else 0

    # Sort districts by flood_ratio descending for balanced distribution
    sorted_districts = sorted(
        district_stats.keys(),
        key=lambda d: district_stats[d]["flood_ratio"],
        reverse=True,
    )

    # Alternating greedy: assign each district to whichever split currently
    # has fewer flood patches (relative to its target), subject to 80/20 size.
    train_count = 0
    val_count = 0
    train_flood = 0
    val_flood = 0
    total = len(trainval_patches)
    target_train = int(total * TRAIN_RATIO)
    target_val = total - target_train
    district_split = {}

    for d in sorted_districts:
        n = district_stats[d]["count"]
        nf = district_stats[d]["flood_count"]

        # Flood ratio so far in each split (avoid div-by-zero)
        train_fr = train_flood / max(train_count, 1)
        val_fr = val_flood / max(val_count, 1)

        # Prefer the split with lower flood ratio (balancing),
        # but respect size constraints
        train_full = train_count + n > target_train + target_train * 0.05
        val_full = val_count + n > target_val + target_val * 0.05

        if val_full or (not train_full and train_fr <= val_fr):
            district_split[d] = "train"
            train_count += n
            train_flood += nf
        else:
            district_split[d] = "val"
            val_count += n
            val_flood += nf

    # Guard: ensure neither split is empty
    if train_count == 0 and sorted_districts:
        largest = max(sorted_districts, key=lambda d: district_stats[d]["count"])
        district_split[largest] = "train"
    elif val_count == 0 and len(sorted_districts) > 1:
        smallest = min(sorted_districts, key=lambda d: district_stats[d]["count"])
        district_split[smallest] = "val"

    for p in trainval_patches:
        p["split"] = district_split.get(p["district"], "train")

    actual_train = sum(1 for p in trainval_patches if p["split"] == "train")
    actual_val = sum(1 for p in trainval_patches if p["split"] == "val")
    train_flood_n = sum(1 for p in trainval_patches
                        if p["split"] == "train" and p["patch_class"] == "flood")
    val_flood_n = sum(1 for p in trainval_patches
                      if p["split"] == "val" and p["patch_class"] == "flood")
    print(f"\n  Spatial split: {actual_train} train, {actual_val} val "
          f"({actual_train / len(trainval_patches):.1%} / "
          f"{actual_val / len(trainval_patches):.1%})")
    print(f"  Flood balance: train {train_flood_n}/{actual_train} "
          f"({train_flood_n / max(actual_train, 1):.1%}), "
          f"val {val_flood_n}/{actual_val} "
          f"({val_flood_n / max(actual_val, 1):.1%})")
    print(f"  Districts: {sum(1 for v in district_split.values() if v == 'train')} train, "
          f"{sum(1 for v in district_split.values() if v == 'val')} val")

    return trainval_patches + test_patches


# ── Phase 3: Per-event band statistics (on full patch set, pre-subsampling)
def compute_unbiased_stats(patches):
    """Compute per-event, per-band mean/std on the FULL patch set (before
    background subsampling) so that statistics are not biased toward flood."""
    by_event = {}
    for p in patches:
        by_event.setdefault(p["event"], []).append(p)

    event_accumulators = {}
    for event_id, event_patches in by_event.items():
        stack_path = LABELS_DIR / event_id / f"{event_id}_input_stack.tif"
        label_path = LABELS_DIR / event_id / f"{event_id}_final_label.tif"

        n_bands = 4
        w_count = np.zeros(n_bands, dtype=np.float64)
        w_mean = np.zeros(n_bands, dtype=np.float64)
        w_m2 = np.zeros(n_bands, dtype=np.float64)

        print(f"  Computing stats for {event_id} ({len(event_patches)} patches)...")
        with rasterio.open(stack_path) as stack_src, \
             rasterio.open(label_path) as label_src:
            for p in event_patches:
                window = Window(
                    col_off=p["x0"], row_off=p["y0"],
                    width=PATCH_SIZE, height=PATCH_SIZE,
                )
                input_data = stack_src.read(window=window).astype(np.float64)
                label_data = label_src.read(1, window=window)

                valid = (label_data != NODATA_UINT8)
                for b in range(n_bands):
                    band = input_data[b]
                    band_valid = valid & np.isfinite(band) & (band != NODATA_FLOAT)
                    vals = band[band_valid]
                    n_new = len(vals)
                    if n_new == 0:
                        continue
                    new_mean = vals.mean()
                    new_m2 = vals.var() * n_new
                    delta = new_mean - w_mean[b]
                    total = w_count[b] + n_new
                    w_mean[b] = (w_count[b] * w_mean[b] + n_new * new_mean) / total
                    w_m2[b] += new_m2 + delta ** 2 * w_count[b] * n_new / total
                    w_count[b] = total

        event_accumulators[event_id] = {
            "count": w_count, "mean": w_mean, "m2": w_m2,
            "n_patches": len(event_patches),
        }

    return event_accumulators


# ── Phase 4: Background subsampling ─────────────────────────────────────
def subsample_background(patches, seed=SEED):
    """Keep all flood patches; randomly retain BG_KEEP_RATIO of background patches."""
    rng = np.random.default_rng(seed)

    flood = [p for p in patches if p["patch_class"] == "flood"]
    bg = [p for p in patches if p["patch_class"] == "background"]

    # Subsample within each split independently
    kept_bg = []
    for split in ("train", "val", "test"):
        split_bg = [p for p in bg if p["split"] == split]
        n_keep = max(1, int(len(split_bg) * BG_KEEP_RATIO))
        if n_keep < len(split_bg):
            idx = rng.choice(len(split_bg), n_keep, replace=False)
            kept_bg.extend(split_bg[i] for i in sorted(idx))
        else:
            kept_bg.extend(split_bg)

    result = flood + kept_bg
    print(f"\n  After subsampling: {len(result)} patches "
          f"({len(flood)} flood + {len(kept_bg)} background)")
    for split in ("train", "val", "test"):
        n = sum(1 for p in result if p["split"] == split)
        nf = sum(1 for p in result if p["split"] == split and p["patch_class"] == "flood")
        print(f"    {split}: {n} ({nf} flood, {n - nf} bg)")

    return result


# ── Phase 5: Extract and save NPZ ───────────────────────────────────────
def extract_and_save(patches, output_dir):
    """Read input stack windows and save each patch as NPZ."""
    for split in ("train", "val", "test"):
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    # Group by event for efficient I/O (one rasterio open per event)
    by_event = {}
    for p in patches:
        by_event.setdefault(p["event"], []).append(p)

    saved = 0
    for event_id, event_patches in by_event.items():
        stack_path = LABELS_DIR / event_id / f"{event_id}_input_stack.tif"
        label_path = LABELS_DIR / event_id / f"{event_id}_final_label.tif"

        print(f"\n  Extracting {len(event_patches)} patches from {event_id}...")
        with rasterio.open(stack_path) as stack_src, \
             rasterio.open(label_path) as label_src:
            for p in event_patches:
                window = Window(
                    col_off=p["x0"], row_off=p["y0"],
                    width=PATCH_SIZE, height=PATCH_SIZE,
                )
                input_data = stack_src.read(window=window).astype(np.float32)
                label_data = label_src.read(1, window=window).astype(np.uint8)

                patch_id = f"{event_id}_{p['row']:04d}_{p['col']:04d}"
                p["patch_id"] = patch_id

                out_path = output_dir / p["split"] / f"{patch_id}.npz"
                np.savez_compressed(out_path, input=input_data, label=label_data)
                saved += 1

                if saved % 500 == 0:
                    print(f"    ... {saved} patches saved")

    print(f"  Total patches saved: {saved}")
    return saved


# ── Phase 5: Per-event band statistics (finalize from accumulators) ──────
def save_event_stats(event_accumulators, output_dir):
    """Finalize and save per-event band statistics from Welford accumulators."""
    all_stats = {}
    for event_id, acc in event_accumulators.items():
        w_mean = acc["mean"]
        w_m2 = acc["m2"]
        w_count = acc["count"]
        std = np.sqrt(w_m2 / np.maximum(w_count, 1))

        stats = {
            "event": event_id,
            "n_patches": acc["n_patches"],
            "bands": ["VV_pre", "VH_pre", "VV_post", "VH_post"],
            "mean": w_mean.tolist(),
            "std": std.tolist(),
            "pixel_count": w_count.tolist(),
        }
        all_stats[event_id] = stats

        stats_path = output_dir / f"stats_{event_id}.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  {event_id}: mean={[f'{m:.2f}' for m in w_mean]}, "
              f"std={[f'{s:.2f}' for s in std]}")

    return all_stats


# ── Phase 6: Metadata manifest ──────────────────────────────────────────
def save_manifest(patches, output_dir):
    """Save manifest CSV with per-patch metadata."""
    rows = []
    for p in patches:
        rows.append({
            "patch_id": p.get("patch_id", f"{p['event']}_{p['row']:04d}_{p['col']:04d}"),
            "event": p["event"],
            "row": p["row"],
            "col": p["col"],
            "district": p["district"],
            "flood_pct": p["flood_pct"],
            "class": p["patch_class"],
            "split": p["split"],
            "nodata_pct": p["nodata_pct"],
        })

    df = pd.DataFrame(rows)
    manifest_path = output_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    print(f"\n  Manifest saved: {manifest_path} ({len(df)} patches)")
    print(df.groupby(["split", "class"]).size().unstack(fill_value=0).to_string())
    return df


# ── Main pipeline ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--event", type=str, default=None,
                        help="Process a single event ID only")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: ./patches)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "patches"
    output_dir.mkdir(parents=True, exist_ok=True)

    events = EVENTS
    if args.event:
        events = [e for e in EVENTS if e["id"] == args.event]
        if not events:
            print(f"Error: event '{args.event}' not found.")
            print(f"Available: {', '.join(e['id'] for e in EVENTS)}")
            sys.exit(1)

    # Load geoBoundaries once
    print("Loading geoBoundaries ADM2...")
    districts_gdf = gpd.read_file(GEOBOUNDARIES_PATH)
    print(f"  {len(districts_gdf)} districts loaded (CRS: {districts_gdf.crs})")

    # ── Phase 1: Grid & filter ──
    print("\n" + "=" * 60)
    print("PHASE 1: Grid, filter, and assign districts")
    print("=" * 60)

    all_patches = []
    for event in events:
        eid = event["id"]
        label_path = LABELS_DIR / eid / f"{eid}_final_label.tif"
        stack_path = LABELS_DIR / eid / f"{eid}_input_stack.tif"

        if not label_path.exists() or not stack_path.exists():
            print(f"\n⚠ {eid}: missing rasters — skipping")
            continue

        print(f"\n── {eid} ──")
        with rasterio.open(label_path) as src:
            transform = src.transform
            crs = src.crs

        event_patches = build_patch_grid(eid, label_path, transform, crs, districts_gdf)
        for p in event_patches:
            p["_role"] = event["role"]
        all_patches.extend(event_patches)

    if not all_patches:
        print("No patches generated. Check input data.")
        sys.exit(1)

    print(f"\nTotal patches after filtering: {len(all_patches)}")

    # ── Phase 2: Spatial split ──
    print("\n" + "=" * 60)
    print("PHASE 2: Spatial train/val/test split")
    print("=" * 60)

    all_patches = assign_spatial_split(all_patches)

    # ── Phase 3: Per-event statistics (computed BEFORE subsampling for unbiased stats) ──
    print("\n" + "=" * 60)
    print("PHASE 3: Per-event band statistics (full patch set)")
    print("=" * 60)

    event_accumulators = compute_unbiased_stats(all_patches)

    # ── Phase 4: Background subsampling ──
    print("\n" + "=" * 60)
    print("PHASE 4: Background subsampling")
    print("=" * 60)

    all_patches = subsample_background(all_patches)

    # ── Phase 5: Extract NPZ (stats accumulated during extraction) ──
    print("\n" + "=" * 60)
    print("PHASE 5: Extract and save NPZ patches")
    print("=" * 60)

    extract_and_save(all_patches, output_dir)

    # ── Phase 5b: Save statistics ──
    print("\n" + "=" * 60)
    print("PHASE 5b: Save per-event band statistics")
    print("=" * 60)

    save_event_stats(event_accumulators, output_dir)

    # ── Phase 6: Manifest CSV ──
    print("\n" + "=" * 60)
    print("PHASE 6: Metadata manifest")
    print("=" * 60)

    save_manifest(all_patches, output_dir)

    print("\n" + "=" * 60)
    print(f"Pipeline complete. Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
