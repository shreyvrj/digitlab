"""Independent PyTorch layers with the same starting values and SGD rule."""

import torch
from torch import nn

from digitlab.model import unpack


class Reference(nn.Module):
    def __init__(self, initial, device="cpu", dtype=torch.float32):
        super().__init__()
        self.first = nn.Linear(784, 128, device=device, dtype=dtype)
        self.second = nn.Linear(128, 10, device=device, dtype=dtype)
        w1, b1, w2, b2 = unpack(torch.from_numpy(initial))
        with torch.no_grad():
            for param, value in zip(self.parameters(), (w1.T, b1, w2.T, b2), strict=True):
                param.copy_(value)

    def forward(self, x):
        h = self.first(x).relu()
        return self.second(h), h

    def flat(self, gradients=False):
        parts = []
        for param in self.parameters():
            tensor = param.grad if gradients else param.detach()
            parts.append((tensor.T if tensor.ndim == 2 else tensor).flatten())
        return torch.cat(parts).cpu().numpy()
