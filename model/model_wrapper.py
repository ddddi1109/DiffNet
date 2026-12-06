import torch
from torch import optim, nn


class ModelWrapper(nn.Module):
    def __init__(self, blocks, lr=0.001):
        super().__init__()
        self.blocks = blocks
        self.optimizer = optim.Adam(list(self.blocks.parameters()), lr=lr)
        self.criterion = nn.CrossEntropyLoss()

    def predict(self, **kwargs):
        with torch.no_grad():
            logits = self.blocks(**kwargs)
        return logits

    def forward(self, targets, kwargs):
        logits = self.blocks(*kwargs)
        loss = self.criterion(logits, targets)
        if self.training:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return logits, targets, loss
