from pathlib import Path
import os
import torch
from dotenv import load_dotenv
load_dotenv()

environment = os.getenv("ENVIRONMENT", "local")

CONFIG_LOCAL ={
    ## dataset paths
    "raw_data_path": Path("../data/raw/house_plant_species/"),
    "train_data_path": Path("../data/processed/house_plant_species/train/"),
    "val_data_path": Path("../data/processed/house_plant_species/val/"),
    "test_data_path": Path("../data/processed/house_plant_species/test/"),
    "models_path": Path("../results/models/"),
    "figures_path": Path("../results/figures/"),
    "evaluation_path": Path("../results/evaluation/"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

CONFIG_COLAB ={
    ## dataset paths
    "raw_data_path": Path("../content/house_plant_species/"),
    "train_data_path": Path("../content/processed/train/"),
    "val_data_path": Path("../content/processed/val/"),
    "test_data_path": Path("../content/processed/test/"),
    "models_path": Path("../content/models/"),
    "figures_path": Path("../content/figures/"),
    "evaluation_path": Path("../content/evaluation/"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

if environment == "local":
    CONFIG = CONFIG_LOCAL
elif environment == "colab":
    CONFIG = CONFIG_COLAB
else:
    raise ValueError(f"Invalid environment: {environment}. Must be 'local' or 'colab'.")
