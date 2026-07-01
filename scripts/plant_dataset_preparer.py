import argparse
from pathlib import Path
import logging
from typing import List, Dict, Tuple
import torch
from PIL import Image
from tqdm.auto import tqdm
from collections import Counter
from fractions import Fraction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PlantDatasetPreparer:
    
    @staticmethod
    def get_image_paths_and_labels(dataset_path: Path):
        path_list = [file for file in dataset_path.glob("**/*.*") if file.is_file()]
        class_names = PlantDatasetPreparer.get_class_names(path_list)
        class_idx = {class_name: i for i, class_name in enumerate(class_names)}
        return path_list, class_idx

    @staticmethod
    def get_class_idx_from_path_list(path_list: List[Path]) -> Dict[str, int]:
        class_names = PlantDatasetPreparer.get_class_names(path_list)
        class_idx = {class_name: i for i, class_name in enumerate(class_names)}
        return class_idx

    @staticmethod
    def create_sample_dataset(path_list: List[Path], class_idx: Dict[str, int], sample_ratio: float = 0.1) -> List[Path]:
        sample_dataset = []
        for class_name, idx in class_idx.items():
            class_images = [file for file in path_list if file.parent.stem == class_name]
            sample_size = max(1, int(len(class_images) * sample_ratio))
            sampled_images = torch.randperm(len(class_images))[:sample_size]
            sample_dataset.extend([class_images[i] for i in sampled_images])
        return sample_dataset
    
    @staticmethod
    def train_test_split_dataset(path_list: List[Path], class_idx: Dict[str, int],
                                train_ratio: float = 0.8, random_seed: int = 42) -> Tuple[List[Path], List[Path]]:
        
        if random_seed is not None:
            torch.manual_seed(random_seed)

        train_dataset = []
        val_dataset = []
        for class_name, idx in class_idx.items():
            class_images = [file for file in path_list if file.parent.stem == class_name]
            train_size = max(1, int(len(class_images) * train_ratio))
            sampled_images = torch.randperm(len(class_images))
            train_dataset.extend([class_images[i] for i in sampled_images[:train_size]])
            val_dataset.extend([class_images[i] for i in sampled_images[train_size:]])
        return train_dataset, val_dataset
    
    @staticmethod
    def get_class_names(images_path: List[Path]) -> List[str]:
        return sorted(list(set([file.parent.stem for file in images_path])))
    
    @staticmethod
    def save_dataset(dataset: List[Path], save_dir: str):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for img_path in tqdm(dataset, desc=f"Saving images to {save_dir}"):
            class_name = img_path.parent.stem
            class_dir = save_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            new_img_path = class_dir / img_path.name
            img = Image.open(img_path)
            img.save(new_img_path, format=img.format, quality=95)

        print(f"Saved {len(dataset)} images to {save_dir}")
    
    @staticmethod
    def get_class_distribution(dataset: List[Path], class_idx: Dict[str, int]) -> Dict[str, int]:
        class_distribution = {class_name: 0 for class_name in class_idx.keys()}
        for img_path in dataset:
            class_name = img_path.parent.stem
            if class_name in class_distribution:
                class_distribution[class_name] += 1
        return class_distribution
    
    @staticmethod
    def get_class_name(image_path: Path) -> str:
        return image_path.parent.stem
    
    @staticmethod
    def calculate_images_aspect_ratio(dataset: List[Path], max_return=10) -> Dict[str, int]:
        ratios = []
        for img_path in dataset:
            img = Image.open(img_path)
            width, height = img.size
            aspect_ratio = Fraction(width, height).limit_denominator(100)
            aspect_ratio_str = f"{aspect_ratio.numerator}/{aspect_ratio.denominator}"
            ratios.append(aspect_ratio_str)
        return dict(Counter(ratios).most_common(max_return))
    
    @staticmethod
    def filter_corrupt_list(image_list: List[Path]) -> List[Path]:
        corrupt_files = []
        for file_path in tqdm(image_list, desc="Checking images"):
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    img.load()
            except (IOError, SyntaxError) as e:
                logger.warning(f"Corrupt image file detected: {file_path} - {e}")
                corrupt_files.append(file_path)
        return corrupt_files
    
if __name__ == "__main__":
    data_path = "data/raw/"
    save_path = "data/processed/"
    train_ratio = 0.8
    test_ratio = 0.5
    sample_ratio = 0.1
    random_seed = 42

    arguments = argparse.ArgumentParser(description="Prepare dataset for Plant Identifier")
    arguments.add_argument("--data_path", type=str, default=data_path, help=f"Path to the raw dataset (default: {data_path})")
    arguments.add_argument("--no-save",action="store_true", help=f"Whether to save the processed dataset (default: True)")
    arguments.add_argument("--save_path", type=str, default=save_path, help=f"Path to save the processed dataset (default: {save_path})")
    arguments.add_argument("--random_seed", type=int, default=random_seed, help=f"Random seed for reproducibility (default: {random_seed})")
    arguments.add_argument("--train_ratio", type=float, default=train_ratio, help=f"Ratio of the training dataset (default: {train_ratio})")
    arguments.add_argument("--use-sample", action="store_true", help=f"Whether to create a sample dataset (default: False)")
    arguments.add_argument("--test_ratio", type=float, default=test_ratio, help=f"Ratio of the test dataset within the validation and test split (default: {test_ratio})")
    arguments.add_argument("--sample_ratio", type=float, default=sample_ratio, help=f"Ratio of the sample dataset (default: {sample_ratio})")
    args = arguments.parse_args()

    path_list, class_idx = PlantDatasetPreparer.get_image_paths_and_labels(Path(args.data_path))
    if args.use_sample:
        path_list = PlantDatasetPreparer.create_sample_dataset(path_list, class_idx, sample_ratio=args.sample_ratio)

    train_dataset, val_test_dataset = PlantDatasetPreparer.train_test_split_dataset(path_list, class_idx, train_ratio=args.train_ratio, random_seed=args.random_seed)
    val_dataset, test_dataset = PlantDatasetPreparer.train_test_split_dataset(val_test_dataset, class_idx, train_ratio=1 - args.test_ratio, random_seed=args.random_seed)
    
    if not args.no_save:
        if args.use_sample:
            save_path = Path(args.save_path) / "sample"
        else:
            save_path = Path(args.save_path) 
        save_path.mkdir(parents=True, exist_ok=True)
        PlantDatasetPreparer.save_dataset(train_dataset, save_path / "train")
        PlantDatasetPreparer.save_dataset(val_dataset, save_path / "val")
        PlantDatasetPreparer.save_dataset(test_dataset, save_path / "test")
