from torch import nn
import torch

class HARNet(nn.Module):
    """
    Simple feedforward network for time series forecasting, with 2 hidden layers of 16 units each.
    """
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1) 
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def train_model_HARNet(X_train: torch.Tensor, y_train: torch.Tensor, lr: float = 1e-3, n_epochs: int = 3000) -> HARNet:
    """
    Train a HARNet model on the given data.

    Parameters
    ----------
    X_train : tensor of shape (n_samples, n_features)
        The training data.
    y_train : tensor of shape (n_samples,)
        The target values.
    lr : float, optional
        The learning rate, by default 1e-3
    n_epochs : int, optional
        The number of epochs, by default 3000
    
    Returns
    -------
    model : HARNet
        The trained model.
    """
    model = HARNet(input_dim = X_train.shape[1])
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(n_epochs):
        pred = model(X_train)
        loss = loss_fn(pred, y_train)

        optim.zero_grad()
        loss.backward()
        optim.step()

        if epoch % 500 == 0:
            print(f"Epoch: {epoch}, Loss: {loss.item()}")

    return model