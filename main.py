import torch
from torchvision.transforms import v2

import argparse
from pprint import pprint

from src.llm.client import generate_care_plan, load_llm_model
from src.llm.prompts import build_care_prompt
from src.models.cnn import load_pretrained_model
from pathlib import Path
from src import CONFIG
from src.models.prediction import Predictor
from src.utils import get_current_season


def main(image_path: Path, llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"):

    print("\n" + "=" * 60)
    print("CNN MODEL")
    print("=" * 60)
    print(f"\n")
    cnn_model_name = "mobile_net_v2"
    cnn_model_path = "./results/models/mobilenet_v2/mobile_net_v2_best_model.pt"
    cnn_model, class_idx = load_pretrained_model(cnn_model_name, cnn_model_path)

    print(f"1-Loaded CNN model: {cnn_model_name} from {cnn_model_path}")
    print(f"\n")
    pred_transform = v2.Compose([
        v2.Resize(256, antialias=True),   
        v2.CenterCrop(224),         
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    print(f"2-Predicting top 3 classes for image: {image_path}")
    print(f"\n")
    top_3_predictions = Predictor(model=cnn_model, class_idx=class_idx, transform=pred_transform).predict(image_path, top_k=3)
    
    print(f"3-Top 3 predictions")
    for i, (label, prob) in enumerate(top_3_predictions, start=1):
        print(f"\t\t{i}. {label} (Probability: {float(prob):.4f})")
    
    print(f"\n")
    prediction_data = {
        'top3_predictions': top_3_predictions,
        'user_location': 'Ljubljana, Slovenia',
        'current_season': get_current_season(),
    }

    print("\n" + "=" * 60)
    print("LLM MODEL")
    print("=" * 60)
    print(f"\n")
    
    llm_model, tokenizer = load_llm_model(llm_model_name)

    print(f"\n1-Loaded LLM model: {llm_model_name}")
    print(f"\n")
    
    messages = build_care_prompt(prediction_data)
    
    pprint(f"\nPrompt for LLM model:\n{messages}")
    print(f"\n")
    
    print(f"2-Generating care plan using LLM model: {llm_model_name}")
    print(f"\n")
    
    parsed, _ = generate_care_plan(llm_model, tokenizer, messages)

    print("\n" + "=" * 60)
    print("PARSED LLM RESPONSE")
    print("=" * 60)
    pprint(parsed)
    print(f"\n")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plant Identifier & AI Care Assistant")
    parser.add_argument("image_path", type=Path, help="Path to the image file")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="LLM model name (default: Qwen/Qwen2.5-3B-Instruct)")
    args = parser.parse_args()

    image_path = Path(args.image_path)
    print(f"Using image: {image_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    main(image_path, args.llm_model)
