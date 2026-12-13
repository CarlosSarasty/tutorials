import numpy as np
import torch
from tqdm import tqdm

class MultiModelTrainer:
    def __init__(self, models: dict, optimizers: dict, schedulers: dict, criterion, device):
        self.models = {name: m.to(device) for name, m in models.items()}
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.criterion = criterion
        self.device = device

    @staticmethod
    def accuracy(y_pred, y_true):
        top_class = y_pred.argmax(dim=1)
        return (top_class == y_true).float().mean().item()

    def train_epoch(self, trainloader):
        for m in self.models.values():
            m.train()

        metrics = {name: {"loss": 0.0, "acc": 0.0} for name in self.models}

        for images, labels in tqdm(trainloader, leave=False):
            images, labels = images.to(self.device), labels.to(self.device)

            for name, model in self.models.items():
                self.optimizers[name].zero_grad()
                logits = model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizers[name].step()

                metrics[name]["loss"] += loss.item()
                metrics[name]["acc"] += self.accuracy(logits, labels)

        n_batches = len(trainloader)
        return {
            name: (m["acc"] / n_batches, m["loss"] / n_batches)
            for name, m in metrics.items()
        }

    def valid_epoch(self, validloader):
        for m in self.models.values():
            m.eval()

        metrics = {name: {"loss": 0.0, "acc": 0.0} for name in self.models}

        with torch.inference_mode():
            for images, labels in tqdm(validloader, leave=False):
                images, labels = images.to(self.device), labels.to(self.device)

                for name, model in self.models.items():
                    logits = model(images)
                    loss = self.criterion(logits, labels)

                    metrics[name]["loss"] += loss.item()
                    metrics[name]["acc"] += self.accuracy(logits, labels)

        n_batches = len(validloader)
        return {
            name: (m["acc"] / n_batches, m["loss"] / n_batches)
            for name, m in metrics.items()
        }

    def fit(self, trainloader, validloader, n_epochs):
        best_losses = {name: np.inf for name in self.models}

        for epoch in range(n_epochs):
            train_res = self.train_epoch(trainloader)
            valid_res = self.valid_epoch(validloader)

            print(f"\n--- Epoch {epoch + 1}/{n_epochs} ---")
            for name in self.models:
                if self.schedulers.get(name):
                    self.schedulers[name].step()

                t_acc, t_loss = train_res[name]
                v_acc, v_loss = valid_res[name]

                if v_loss < best_losses[name]:
                    torch.save(self.models[name].state_dict(), f"model_{name}.pt")
                    best_losses[name] = v_loss
                    print(f"[{name}] Saved best model (val_loss: {v_loss:.4f})")

                print(f"[{name}] Train Loss: {t_loss:.4f}, Acc: {t_acc:.4f} | Valid Loss: {v_loss:.4f}, Acc: {v_acc:.4f}")
