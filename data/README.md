# data/

Nothing in this folder is committed except this README and the split ID lists in `splits/`
(enforced by `.gitignore` and the pre-commit large-file hook).

| Folder | Contents | How it is made |
|---|---|---|
| `raw/` | downloads, untouched | by hand (below) |
| `interim/` | cleaned Parquet tables | ReefNet / MLC ingest |
| `patches/` | 256 px point-centred crops in shards | patch cutting |
| `manifests/` | image and patch manifests with hashes | ingest and patch cutting |
| `splits/` | train/val/test ID lists + `TEST_HASH.txt` (tracked) | split step |

## Downloads

1. **ReefNet annotations**: <https://huggingface.co/datasets/ReefNet/ReefNet-1.0>
   → `raw/All_ReefNet_annotations.csv`, plus `ReefNet_labelmapping.xlsx`.
   Images are not on HF. `python -m reefwatch.data.fetch_patches --tiers S test` downloads the
   subset images from CoralNet and cuts the patches (public sources need no login; optional
   credentials go in `.env`). It can be stopped and restarted; `interim/coralnet_fetch_log.csv`
   records every image's status (`ok`, `not_found`, `source_private`, `download_error`, ...).
   Output: `patches/parts/<source_id>/<image_id>.parquet` per image, then shards in
   `patches/<tier>/patches_00000.parquet` ...
   On a slow home connection, run it on Google Colab instead with
   `notebooks/04_fetch_patches_colab.ipynb` (data root on Google Drive, `--root`).
   Then `python -m reefwatch.data.build_manifest --tiers S test` (or
   `notebooks/05_build_manifest_colab.ipynb`) writes `manifests/images.parquet` and
   `manifests/points.parquet` and marks duplicate images (pHash, see `docs/DECISIONS.md`).
   `python -m reefwatch.data.splits` then writes `manifests/splits.parquet`, the id lists in
   `splits/` and `splits/TEST_HASH.txt`. For training, `python -m reefwatch.data.datasets --out DIR`
   copies the usable patches to local JPEG files (`notebooks/06_train_colab.ipynb`).
2. **Red Sea Global test set**: `ReefNet_RSG-TestDataset_images.zip` from the same HF page → `raw/`.
3. **Moorea Labeled Corals**: EDI package `knb-lter-mcr.5006`
   (<https://portal.edirepository.org/nis/mapbrowse?packageid=knb-lter-mcr.5006.3>) → `raw/mlc/`.
   [UNVERIFIED — check: package revision number and file names on the EDI page.]
   Then check `mlc.filename_pattern` in `configs/data.yaml` against the real file names and run
   `python -m reefwatch.data.ingest_mlc` (or `notebooks/02_mlc_gate.ipynb`).

4. **NOAA NCRMP permanent sites** (main before/after test set):
   - Labels: `NCRMP_BENTHIC_COVER_FIXED_PACIFIC_2012-2025.csv` (49 MB) from NCEI accession 0317416
     (listed on <https://www.fisheries.noaa.gov/inport/item/78600>; files under
     <https://www.ncei.noaa.gov/data/oceans/archive/arc0247/0317416/1.1/data/0-data/>, which also
     holds the data dictionary). Save it under `raw/noaa/` with its own name, then run
     `python -m reefwatch.data.ingest_noaa` (add `--root` for a Drive folder).
   - Photos: per region and year, linked from <https://www.fisheries.noaa.gov/inport/item/71813>
     (zips of 3 to 24 GB). Not downloaded whole: `python -m reefwatch.data.noaa_photos` (or
     `notebooks/07_noaa_photos_colab.ipynb`) reads only the photos of the labelled site pairs and
     writes 1024 px copies to `raw/noaa/images/<visit>/` and patches to `patches/noaa/<visit>/`.

Record the download date and file sizes in `docs/DECISIONS.md`.
