from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score
import logging
import torch

from .cnn import BaseModel


class TrainingPipeline:
    def __init__(self, model: BaseModel, criterion, optimizer, device):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

    def train_step(self, dataloader):
        self.model.train()
        total_loss = 0.0
        train_acc = 0.0
        
        for inputs, labels in dataloader:    
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels.squeeze())
            loss.backward()
            train_acc += accuracy_score(labels.cpu().numpy(), torch.softmax(outputs, dim=1).argmax(dim=1).cpu().numpy())
            self.optimizer.step()
            total_loss += loss.item()        
        total_loss /= len(dataloader)
        train_acc /= len(dataloader)

        return total_loss, train_acc


    @torch.inference_mode()    
    def validate_step(self, dataloader):
    
        loss = 0.0
        all_labels = []
        all_probs = []
        self.model.eval()
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1).argmax(dim=1).cpu().numpy())
            loss += self.criterion(outputs, labels.squeeze()).item()

        loss = loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_probs)
        return loss, accuracy

    @torch.inference_mode()  
    def test_step(self, dataloader):
        self.model.eval()

        loss = 0.0
        all_labels = []
        all_probs = []
        
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            loss += self.criterion(outputs, labels.squeeze())
            
            probs = torch.softmax(outputs, dim=1).argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
        
        loss = loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_probs)
        return loss.item(), accuracy, all_labels, all_probs  
    
    def fit(self, train_loader, val_loader, epochs, class_idx, checkpoint_path=None , scheduler=None):
        
        loss_history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }

        max_accuracy = 0.0

        for epoch in tqdm(range(epochs), desc="Training Progress"):
            train_loss, train_accuracy = self.train_step(train_loader)
            val_loss, val_accuracy = self.validate_step(val_loader)
            loss_history["train_loss"].append(train_loss)
            loss_history["train_accuracy"].append(train_accuracy)
            loss_history["val_loss"].append(val_loss)
            loss_history["val_accuracy"].append(val_accuracy)

            if val_accuracy > max_accuracy and checkpoint_path:
                max_accuracy = val_accuracy
                self.model.save_model(version=f"epoch_{epoch+1}_val_acc_{val_accuracy:.4f}", path=checkpoint_path, loss_history=loss_history, class_idx=class_idx)
            if (epoch % 10 == 0 if epochs > 10 else True):
                logging.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            if scheduler:
                scheduler.step()
        return loss_history