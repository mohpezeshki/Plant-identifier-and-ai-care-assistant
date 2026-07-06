import torch
from torchvision import transforms
from PIL import Image
from .cnn import BaseModel
from pathlib import Path
from typing import List, Tuple, Union
import numpy as np

class Predictor:
    def __init__(self, model: BaseModel, class_idx: dict[str, int], transform: transforms.Compose = None, device='cpu'):
        self.device = device
        self.model = model.to(device)
        self.model.eval()
        self.class_idx = class_idx
        self.transform = transform

    def predict(self, image: Union[Path, str, Image.Image], top_k: int = 1) -> Tuple[str, float]:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor).squeeze()
            probs = torch.softmax(output, dim=0)
            top_idx = probs.topk(top_k).indices
            top_probs = probs.topk(top_k).values

        class_name =  np.array(list(self.class_idx.keys()))[top_idx.cpu().numpy()] 
        return [
            (str(class_name[i]), str(top_probs[i].cpu().numpy())) for i in range(top_k)
        ]