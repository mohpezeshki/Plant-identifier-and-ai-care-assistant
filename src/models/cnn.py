import os
from torch import nn
import torchvision
from torchvision.models import efficientnet_b0, resnet50
import torch
from torchsummary import summary


def _conv_block(in_c, out_c, pool=False):
    layers = [nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)]
    if pool: layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


        
class BaseModel(nn.Module):

    def __init__(self):
        super(BaseModel, self).__init__()


    def forward(self, x):
        raise NotImplementedError("Subclasses should implement this method.")
    
    

    def __name__(self):
        return self.__class__.__name__

    def save_model(self,version, path, loss_history, class_idx):
        """
        Saves the model weights to the specified path.

        args:
            version: str, version of the model.
            path: str, path to save the model file.
            loss_history: dict, history of loss values.
            class_idx: dict, mapping of class indices to class labels.
        """
        save_path = f"{path}/{self.__name__()}"
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save({
                    'version': version,
                    'model_state_dict': self.state_dict(),
                    'loss_history': loss_history,
                    'class_idx': class_idx, 
                    'idx_to_class': {v: k for k, v in class_idx.items()},
                }, f"{save_path}/model_{version}.pt")
        
        print(f"Model saved to {save_path}/model_{version}.pt")
        

    def summary(self, input_size=(3, 256, 256), device='cuda'):
        """
        Prints a summary of the model architecture.

        args:
            input_size: tuple, size of the input tensor (C, H, W).
            device: str, device to run the summary on ('cuda' or 'cpu').
        """
        summary(self.to(device), input_size=input_size)
    


class ResNet9(BaseModel):
    def __init__(self, in_channels, num_classes):
        super(ResNet9, self).__init__()
        self.conv1 = _conv_block(in_channels, 64)
        self.conv2 = _conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(_conv_block(128, 128), _conv_block(128, 128))
        self.conv3 = _conv_block(128, 256, pool=True)
        self.conv4 = _conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(_conv_block(512, 512), _conv_block(512, 512))
        self.classifier = nn.Sequential(nn.MaxPool2d(4), nn.Flatten(), nn.Linear(512*64, num_classes))

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)
    


class MobileNetV2(BaseModel):
    def __init__(self, num_classes: int, is_frozen: bool = True):
        super(MobileNetV2, self).__init__()
        self.sequence = torchvision.models.mobilenet_v2(weights='IMAGENET1K_V2')        
        # if is_frozen is True, freeze all layers except the classifier => Transfer-learning
        # if is_frozen is False, all layers are trainable => Fine-tuning
        if is_frozen:
            for param in self.sequence.parameters():
                param.requires_grad = False

        self.sequence.classifier[1] = nn.Linear(self.sequence.classifier[1].in_features, num_classes)


    def forward(self, x):
        return self.sequence(x)
    
    def __name__(self):
        return "mobilenet_v2"
    
class ResNet50(BaseModel):
    def __init__(self, num_classes: int, is_frozen: bool = True):
        super(ResNet50, self).__init__()
        self.sequence = resnet50(weights='IMAGENET1K_V2')


        # if is_frozen is True, freeze all layers except the classifier => Transfer-learning
        # if is_frozen is False, all layers are trainable => Fine-tuning
        if is_frozen:
            for param in self.sequence.parameters():
                param.requires_grad = False

        self.sequence.fc = nn.Linear(self.sequence.fc.in_features, num_classes)

    def forward(self, x):
        return self.sequence(x)
    

    def __name__(self):
        return "resnet_50"

class EfficientNetB0(BaseModel):
    def __init__(self, num_classes: int, is_frozen: bool = True):
        super(EfficientNetB0, self).__init__()
        self.sequence = efficientnet_b0(weights='IMAGENET1K_V1')
        
        # if is_frozen is True, freeze all layers except the classifier => Transfer-learning
        # if is_frozen is False, all layers are trainable => Fine-tuning
        if is_frozen:
            for param in self.sequence.parameters():
                param.requires_grad = False

        self.sequence.classifier[1] = nn.Linear(self.sequence.classifier[1].in_features, num_classes)

    def forward(self, x):
        return self.sequence(x)
    
    def __name__(self):
        return "efficient_net_b0"
    
def generate_cnn_model(model_name: str, input_channels: int, num_classes: int, is_frozen: bool = False) -> BaseModel:

    """
    generates a CNN model based on the specified model name.

    args:
        model_name: str, name of the model to generate. Options are:
            - "resnet_9": A ResNet model with 9 layers.
            - "efficient_net_b0": An EfficientNet-B0 model.
            - "resnet_50": A ResNet model with 50 layers.
        input_channels: int, number of input channels for the model (e.g., 3 for RGB images).
        num_classes: int, number of output classes for the model.
        is_frozen: bool, if True, the model's weights will be frozen (not trainable) except for the classifier layer.(Just for EfficientB0 and ResNet50)
    Returns:
        An instance of the specified CNN model.
    """
    if model_name == "resnet_9":
        return ResNet9(input_channels, num_classes)
    elif model_name == "efficient_net_b0":
        return EfficientNetB0(num_classes, is_frozen)
    elif model_name == "resnet_50":
        return ResNet50(num_classes, is_frozen)
    elif model_name == "mobile_net_v2":
        return MobileNetV2(num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    

def get_model_names() -> list:
    """
    Returns a list of available CNN model names.
    """
    return ["resnet_9", "efficient_net_b0", "resnet_50", "mobile_net_v2"]


def load_pretrained_model(model_name: str, model_path):
    """
    Loads a pretrained model from the specified path.

    args:
        model_name: str, name of the model to load. Options are:
            - "resnet_9": A ResNet model with 9 layers.
            - "efficient_net_b0": An EfficientNet-B0 model.
            - "mobile_net_v2": A MobileNetV2 model.
            - "resnet_50": A ResNet model with 50 layers.
        model_path: str, path to the pretrained model file.

    Returns:
        An instance of the specified CNN model with loaded weights.
    """
    if model_name not in get_model_names():
        raise ValueError(f"Unknown model name: {model_name}")

    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    state_dict = checkpoint["model_state_dict"]
    class_idx = checkpoint["class_idx"]

    if model_name == "resnet_9":
        model = ResNet9(input_channels=3, num_classes=len(class_idx))
    elif model_name == "mobile_net_v2":
        model = MobileNetV2(num_classes=len(class_idx))
    elif model_name == "efficient_net_b0":
        model = EfficientNetB0(num_classes=len(class_idx))
    elif model_name == "resnet_50":
        model = ResNet50(num_classes=len(class_idx))
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    model.load_state_dict(state_dict)

    return model, class_idx