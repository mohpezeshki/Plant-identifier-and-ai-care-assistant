from matplotlib import pyplot as plt
from src.config import CONFIG
from pathlib import Path
from PIL import Image
from typing import List

def plot_class_distribution(class_distribution, title="Class Distribution", save_path=None):
    """ Plots the class distribution as a bar chart and saves the figure to the specified path.
    args:
        class_distribution (dict): A dictionary containing class names as keys and their corresponding counts as values
        title (str): The title of the plot
    """
    plt.figure(figsize=(12, 6))
    plt.bar(class_distribution.keys(), class_distribution.values())
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=90)
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / f"{title.replace(' ', '_').lower()}.png", bbox_inches='tight')
        print(f"Figure saved to: {save_path / f'{title.replace(' ', '_').lower()}.png'}")
    plt.show()

def show_grid_image(image_paths: List[Path], figsize=(15, 15) , title="Image Grid" , save_path=None, n_rows=3, n_cols=3):
    """ Displays a  grid of images given their paths.
    args:
        image_paths (list): A list of image paths
    """

    if len(image_paths) < n_rows * n_cols:
        raise ValueError(f"Not enough images to fill the grid. Required: {n_rows * n_cols}, Provided: {len(image_paths)}")
    r,c = n_rows,n_cols
    fig, axes = plt.subplots(r,c,figsize=figsize)
    for i in range(r):
        for j in range(c):
            img_path = image_paths[i*c + j]
            image = Image.open(img_path)
            axes[i, j].imshow(image)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"Class: {img_path.parent.stem}", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=20)
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path / f"{title.replace(' ', '_').lower()}.png", bbox_inches='tight')
        print(f"Figure saved to: {save_path / f'{title.replace(' ', '_').lower()}.png'}")
    plt.show()


def plot_image_aspect_ratios(aspect_ratios: dict, title="Image Aspect Ratios", save_path=None, figsize=(12, 6)):
    """ Plots the distribution of image aspect ratios as a bar chart and saves the figure to the specified path.
    args:
        aspect_ratios (dict): A dictionary of image aspect ratios and their counts
        title (str): The title of the plot
    """
    plt.figure(figsize=figsize)
    bar = plt.bar(aspect_ratios.keys(), aspect_ratios.values())
    plt.bar_label(bar, label_type='edge')
    plt.title(title)
    plt.xlabel("Aspect Ratio (Width / Height)")
    plt.ylabel("Number of Images")
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / f"{title.replace(' ', '_').lower()}.png", bbox_inches='tight')
        print(f"Figure saved to: {save_path / f'{title.replace(' ', '_').lower()}.png'}")
    plt.show()

def plot_loss_history(loss_history, title="Loss and Accuracy History", save_path=None, figsize=(12, 5)):
    """ Plots the training and validation loss and accuracy history as line plots and saves the figure to the specified path.
    args:
        loss_history (dict): A dictionary containing training and validation loss and accuracy history
        example: {
            'train_loss': [...],
            'val_loss': [...],
            'train_accuracy': [...],
            'val_accuracy': [...]
        }
        title (str): The title of the plot
        save_path (str): The path to save the plot
        figsize (tuple): The size of the figure
    """
    plt.figure(figsize=figsize)
    plt.subplot(1, 2, 1)
    plt.plot(loss_history['train_loss'], label='Train Loss')
    plt.plot(loss_history['val_loss'], label='Validation Loss')
    plt.title('Loss History')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss_history['train_accuracy'], label='Train Accuracy')
    plt.plot(loss_history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy History')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / f"{title.replace(' ', '_').lower()}.png", bbox_inches='tight')
        print(f"Figure saved to: {save_path / f'{title.replace(' ', '_').lower()}.png'}")
    plt.show()