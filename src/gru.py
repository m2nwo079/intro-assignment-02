from torch import nn

# Forecast H steps of OT from the last hidden output of a single-layer GRU
class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, H):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, H)

    def forward(self, x):
        output, _ = self.gru(x)
        return self.fc(output[:, -1, :])
    