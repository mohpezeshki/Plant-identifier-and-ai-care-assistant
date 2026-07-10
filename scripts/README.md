# Scripts

CLI utilities for fetching and preparing the plant image dataset. Run all commands from the project root (paths are resolved relative to your current working directory).

## `download_data.py`

Downloads a dataset either from Kaggle (via `kagglehub`) or from a direct URL.

### CLI usage

```bash
# Download a Kaggle dataset into data/raw/<dataset-name>/
python scripts/download_data.py --dataset kacpergregorowicz/house-plant-species

# Download a file from a URL into data/raw/data.csv
python scripts/download_data.py --url https://example.com/some-file.csv
```

| Flag | Short | Description |
|---|---|---|
| `--dataset` | `-d` | Kaggle dataset identifier (`owner/dataset-name`). Downloads via `kagglehub` and moves the files into `data/raw/<dataset-name>/`. Skips the download if that directory already exists. |
| `--url` | `-u` | Direct URL to a file. Streams the download into `data/raw/data.csv`. |

At least one of `--dataset` / `--url` is required; passing neither just prints a usage hint and exits.

### Functions

#### `download_dataset_from_kaggle(dataset_name: str) -> str`
Downloads a Kaggle dataset with `kagglehub.dataset_download`, then moves its contents into `data/raw/<dataset_name>/`. Returns the destination path as a string. If the destination already exists, skips the download entirely (no re-download / no overwrite).

#### `download_file(url: str, target_path: str) -> str`
Streams a file from `url` to `target_path` in 8 KB chunks, creating parent directories as needed. Raises (and logs) `requests.exceptions.RequestException` on failure — there's no retry.

#### `move_files_to_data_dir(source_dir: str, target_dir: str) -> None`
Internal helper used by `download_dataset_from_kaggle`. Moves every file directly under `source_dir` into `target_dir`. Raises `ValueError` if `source_dir` doesn't exist.

---

## `plant_dataset_preparer.py`

Splits a folder-per-class image dataset into stratified train/val/test sets and writes them to disk. Expects the input directory to contain one subfolder per class, with images inside (e.g. `data/raw/house_plant_species/Aloe Vera/*.jpg`).

### CLI usage

```bash
# Full dataset, 80/10/10 train/val/test split, save to data/processed/
python scripts/plant_dataset_preparer.py --data_path data/raw/house_plant_species

# Dry run — compute the split but skip writing to disk
python scripts/plant_dataset_preparer.py --data_path data/raw/house_plant_species --no-save

# Quick iteration on a 10% sample of the dataset
python scripts/plant_dataset_preparer.py --data_path data/raw/house_plant_species --use-sample --sample_ratio 0.1
```

| Flag | Default | Description |
|---|---|---|
| `--data_path` | `data/raw/` | Root directory containing one subfolder per class. |
| `--save_path` | `data/processed/` | Output directory. Writes `train/`, `val/`, `test/` subfolders here (or under `<save_path>/sample/` if `--use-sample` is set). |
| `--train_ratio` | `0.8` | Fraction of each class assigned to the training set. The remainder is split between val/test per `--test_ratio`. |
| `--test_ratio` | `0.5` | Fraction of the *non-train* remainder assigned to test (the rest goes to val). With the defaults this gives an 80/10/10 split. |
| `--random_seed` | `42` | Seed for the per-class random split, for reproducibility. |
| `--use-sample` | off | If set, first downsamples the dataset via `create_sample_dataset` before splitting. |
| `--sample_ratio` | `0.1` | Fraction of each class kept when `--use-sample` is set. |
| `--no-save` | off | If set, computes the split but does not write any files (useful for checking split sizes first). |

### `PlantDatasetPreparer` (static methods)

#### `get_image_paths_and_labels(dataset_path: Path) -> (list[Path], dict[str, int])`
Walks `dataset_path` for all files, derives the sorted list of class names from the **set of parent directory names actually present in the file list**, and returns `(path_list, class_idx)` where `class_idx` maps class name → integer index.

> ⚠️ Class indices are derived fresh each run from whichever files exist on disk — an empty class folder (no files) will silently be excluded from `class_idx`. Keep this consistent with however `class_idx` is derived at training/inference time, or save `class_idx` alongside any trained model checkpoint.

#### `get_class_idx_from_path_list(path_list: list[Path]) -> dict[str, int]`
Same class → index derivation as `get_image_paths_and_labels`, but takes an already-collected `path_list` instead of walking a directory. Useful when you've already filtered/sampled the file list and just need a fresh `class_idx` for it.

#### `create_sample_dataset(path_list, class_idx, sample_ratio=0.1) -> list[Path]`
Returns a random per-class subsample of `path_list`, taking `max(1, len(class) * sample_ratio)` images per class. Uses `torch.randperm` for the sampling.

#### `train_test_split_dataset(path_list, class_idx, train_ratio=0.8, random_seed=42) -> (list[Path], list[Path])`
Performs a **stratified, per-class** split — for each class, shuffles that class's images and takes the first `train_ratio` fraction as "train" and the rest as "val" (the name is generic; this function is called twice in `__main__` to produce train/val and then val/test). Sets `torch.manual_seed(random_seed)` before shuffling for reproducibility.

#### `get_class_names(images_path: list[Path]) -> list[str]`
Returns the sorted, deduplicated list of parent-directory names across `images_path`.

#### `save_dataset(dataset: list[Path], save_dir: str) -> None`
Copies (re-encodes via `PIL`) each image in `dataset` into `save_dir/<class_name>/<filename>`, creating directories as needed. Prints a summary count when done.

#### `get_class_distribution(dataset: list[Path], class_idx: dict[str, int]) -> dict[str, int]`
Returns a `{class_name: image_count}` dict for every class in `class_idx`, counting only images whose parent directory matches a known class. Classes present in `class_idx` but absent in `dataset` are included with count `0`.

#### `get_class_name(image_path: Path) -> str`
Returns the class name for a single image, i.e. its parent directory name.

#### `calculate_images_aspect_ratio(dataset: list[Path], max_return: int = 10) -> dict[str, int]`
Opens each image with PIL, computes its width/height as a reduced fraction (denominator capped at 100), and returns the `max_return` most common ratios as `{"W/H": count}` pairs (e.g. `{"1/1": 340, "4/3": 120}`). Useful for choosing a crop/resize strategy before training.

#### `filter_corrupt_list(image_list: list[Path]) -> list[Path]`
Opens (and verifies + loads) every image in `image_list` with PIL and returns the subset that fails to open — i.e. the corrupt/unreadable files. Logs a warning per corrupt file found. Does not delete or move anything; run this before `save_dataset` if you want to drop corrupt files from the split.

### Typical workflow

```bash
python scripts/download_data.py --dataset kacpergregorowicz/house-plant-species
python scripts/plant_dataset_preparer.py --data_path data/raw/house-plant-species
```
This produces `data/processed/{train,val,test}/<class_name>/*.jpg`, ready to be loaded by `src.data.PlantDataset`.
