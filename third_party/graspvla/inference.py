import torch
from torch import nn


class ColorModel(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(3, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 3),
        )
        self.model.load_state_dict(torch.load(path, weights_only=True))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(-1, 3)
        x = self.model(x)
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return x


