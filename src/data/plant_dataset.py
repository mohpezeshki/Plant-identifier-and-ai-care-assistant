import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class PlantDataset(Dataset):
    def __init__(self, path_list, class_idx, transform=None):
        self.path_list = path_list
        self.class_idx = class_idx
        self.transform = transform

    def __len__(self):
        return len(self.path_list)
    
    def __getitem__(self, idx):
        img_path = self.path_list[idx]
        image = Image.open(img_path)
        if image.mode == "P" and "transparency" in image.info:
            image = image.convert("RGBA")
        image = image.convert("RGB")
        label = self.class_idx[img_path.parent.stem]

        if self.transform:
            image = self.transform(image)
        image = np.array(image)
        image = torch.from_numpy(image.copy())
        return image, label
    

    def get_class_distribution(self):
        class_counts = {class_name: 0 for class_name in self.class_idx.keys()}
        for img_path in self.path_list:
            class_name = img_path.parent.stem
            class_counts[class_name] += 1
        return class_counts
    
    def idx_to_class(self, idx):
        for class_name, class_index in self.class_idx.items():
            if class_index == idx:
                return class_name
        return None
    
    def class_to_idx(self, class_name):
        return self.class_idx.get(class_name, None)