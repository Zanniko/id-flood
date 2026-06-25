# Indonesia SAR Flood Mapping

Code for multi-temporal Sentinel-1 SAR flood mapping over Indonesian flood
events using U-Net and Attention U-Net models.

## Repository Contents

```text
gee_flood_pipeline.js          Google Earth Engine export pipeline
patch_extraction_pipeline.py   GeoTIFF to NPZ patch extraction pipeline
requirements.txt               Python environment freeze

training/
  train_m1.py                  M1: single-temporal U-Net
  train_m2.py                  M2: multi-temporal U-Net
  train_m3.py                  M3: Attention U-Net, BCE loss
  train_m4.py                  M4: Attention U-Net, weighted combined loss
```

The training scripts are self-contained Kaggle-style scripts. They do not
import a local `training` package.

## Data

The full dataset is expected outside the Git repository.

The patch extraction step also requires Indonesia ADM2 administrative
boundaries from geoBoundaries:

```text
geoBoundaries-IDN-ADM2-all/geoBoundaries-IDN-ADM2.geojson
```

Download source:
https://github.com/wmgeolab/geoBoundaries

Large release artifacts are hosted separately on
Hugging Face: https://huggingface.co/conevonce/id-flood

Patch dataset layout:

```text
patches/
  manifest.csv
  stats_<event>.json
  train/*.npz
  val/*.npz
  test/*.npz
```

Each NPZ patch contains:

```text
input: float32 array, shape (4, 256, 256)
label: uint8 array, shape (256, 256)
```

Input band order:

```text
0 = VV_pre
1 = VH_pre
2 = VV_post
3 = VH_post
```

Label classes:

```text
0 = background / non-flood
1 = flood
2 = permanent water
255 = nodata, where present
```

## Workflow

1. Run `gee_flood_pipeline.js` in the Google Earth Engine Code Editor.
2. Export each event's SAR input stack and label raster.
3. Place exported rasters under:

```text
labels/<event>/<event>_input_stack.tif
labels/<event>/<event>_final_label.tif
```

4. Generate NPZ patches:

```bash
python patch_extraction_pipeline.py --output-dir patches
```

5. Train one of the model variants:

```bash
python training/train_m4.py
```

On Kaggle, upload the `patches/` folder as a dataset and edit the
`KAGGLE_DATASET` variable in the selected training script.

## Model Variants

```text
M1: U-Net, post-event VV/VH only
M2: U-Net, pre/post multi-temporal VV/VH
M3: Attention U-Net, multi-temporal input, BCE loss
M4: Attention U-Net, multi-temporal input, Dice + weighted BCE loss
```

## Environment

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Geospatial packages such as GDAL, rasterio, and geopandas can be sensitive to
system libraries. If installation fails through pip, use a conda/mamba
environment for the geospatial stack.

## Notes

- `*.tif`, `patches/`, `runs/`, model checkpoints, and downloaded boundary data
  are intentionally ignored by Git.
- Administrative boundaries are from geoBoundaries and should be acknowledged
  when used.
