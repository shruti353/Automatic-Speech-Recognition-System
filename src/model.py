import torch
import torch.nn as nn

class SimpleASR(nn.Module):
    def __init__(self, input_dim=16000, hidden_dim=256, vocab_size=30):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        out, _ = self.encoder(x)
        out = self.classifier(out)
        return out