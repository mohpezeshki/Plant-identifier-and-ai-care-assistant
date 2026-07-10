# Notebooks

Exploration, training, and prompt-design notebooks for the project. Run them **from inside `notebooks/`** (open Jupyter there, or `cd notebooks` first) — they resolve paths like `../src`, `../data`, and `../results` relative to that directory, matching `CONFIG_LOCAL` in [`src/config.py`](../src/config.py).

Every notebook starts with the same boilerplate cell: load `.env` (`HF_TOKEN`, `ENVIRONMENT`), add `../src` to `sys.path`, and import `CONFIG` + helpers from `src`. Make sure you've run `uv sync` and created a `.env` file (see the root [README](../README.md#setup)) before starting Jupyter.

## `01_data_exploration.ipynb`

Explores the **raw** dataset before any train/val/test split — run this after downloading the data with [`scripts/download_data.py`](../scripts/README.md) and before splitting it with `plant_dataset_preparer.py`.

| Section | What it does |
|---|---|
| 1. Load dataset paths and class index | `PlantDatasetPreparer.get_image_paths_and_labels(CONFIG["raw_data_path"])` — prints image/class counts |
| 2. Class distribution | Plots images-per-class as a bar chart, saved to `results/figures/raw_dataset_class_distribution.png` |
| 3. Sample image grid | Shows a random 3×3 grid of images, saved to `results/figures/random_images_from_raw_dataset.png` |
| 4. Image size / aspect ratio distribution | Plots the most common width/height ratios, saved to `results/figures/image_aspect_ratios.png` — informs the resize/crop strategy used in training transforms |
| 5. Corrupted/unreadable file scan | Runs `PlantDatasetPreparer.filter_corrupt_list` over the raw dataset and reports any files that fail to open |

Tip: on a large dataset, `PlantDatasetPreparer.create_sample_dataset(...)` can subsample before exploring for faster iteration.

## `02_model_training.ipynb`

Trains and compares four CNN backbones, then selects and test-evaluates the best one. This is the source of the production model loaded by the API and CLI (`results/models/mobilenet_v2/mobile_net_v2_best_model.pt`).

| Section | What it does |
|---|---|
| 0. Download dataset for Google Colab *(optional)* | Clones the repo, mounts Drive, and downloads the dataset via `kagglehub` — only needed when running on Colab instead of locally |
| 1. Load processed train/val/test splits | Either splits the raw dataset in-notebook with `PlantDatasetPreparer.train_test_split_dataset`, or loads already-split folders from `CONFIG["train_data_path"]` / `val_data_path` / `test_data_path` (produced by `scripts/plant_dataset_preparer.py`) |
| 2. Build datasets + dataloaders | Training transform: `RandomResizedCrop(256)`, `RandomHorizontalFlip`, `RandAugment`; `BATCH_SIZE = 32` |
| 3. Instantiate models | Builds `resnet_9`, `mobile_net_v2`, `resnet_50`, `efficient_net_b0` via `generate_cnn_model(...)` and prints each summary |
| 4. Train each model | Each model trained separately with `TrainingPipeline.fit` — `Adam(lr=0.01)` + `StepLR(step_size=5, gamma=0.1)`. The pipeline checkpoints the model to `results/models/<model_name>/model_epoch_<N>_val_acc_<acc>.pt` every time validation accuracy improves |
| 5. Plot loss/accuracy curves | Per-model train/val loss and accuracy curves via `plot_loss_history` |
| 6. Compare val accuracy across models | Builds a comparison table + bar chart across all four models' loss histories, then `choose_best_model` picks the one with the lowest final validation loss |
| 7. Run `test_step` on the best model | Runs the held-out test set through the winning model (MobileNetV2) and reports test loss/accuracy |

**Result:** MobileNetV2 (transfer learning, frozen backbone) was the clear winner at ~81% validation accuracy — see the [root README](../README.md#model-performance) for the full comparison table. Its winning checkpoint was copied to `results/models/mobilenet_v2/mobile_net_v2_best_model.pt`, the fixed path both `main.py` and `src/api/main.py` load at startup.

## `03_llm_experiments.ipynb`

Prompt design and validation for the care-plan LLM (`Qwen/Qwen2.5-3B-Instruct`), run against real CNN predictions from the trained MobileNetV2 model. Requires `HF_TOKEN` in `.env` with access to the model.

| Section | What it does |
|---|---|
| 1. Load model | Loads the production MobileNetV2 checkpoint via `load_pretrained_model` |
| 2. Try a few `prediction_data` scenarios | Runs 5 random raw-dataset images through the classifier, builds `prediction_data` (top-3 predictions + location + season), and calls `build_care_prompt` → `generate_care_plan` for each — useful for probing confident, uncertain, and edge cases |
| 3. Inspect raw vs. parsed output | Prints the LLM's raw text output next to the parsed JSON dict, and spot-checks fields (`species_common_name`, `toxicity_to_pets`, `confidence_note`, `care_schedule` length) |
| 4. Verify `parse_llm_response` | Feeds `parse_llm_response` a handful of hand-written cases — clean JSON, ```` ```json ```` fenced, plain ```` ``` ```` fenced, and invalid — to confirm the fence-stripping logic behaves as expected |

This notebook is the fastest way to iterate on the system/user prompt in [`src/llm/prompts.py`](../src/llm/prompts.py) without going through the full web UI.
