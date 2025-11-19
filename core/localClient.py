import torch
import copy
from torch import nn

class LocalClient:
    """
    Represents a single federated client that performs local training
    and returns its updated model parameters.
    """

    def __init__(self, base_model, dataloader, device, cid):
        # create a private copy of the global model
        self.local_model = copy.deepcopy(base_model)
        self.data_loader = dataloader
        self.device = device
        self.client_id = cid

        # optimizer and loss criterion
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.local_model.parameters(), lr=1e-3
        )

    def train_local(self, epochs: int = 1):
        """Run local training for the given number of epochs."""
        self.local_model.train()

        for _ in range(epochs):
            for x_batch, y_batch in self.data_loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)

                # Forward + backward propagation
                self.optimizer.zero_grad()
                logits = self.local_model(x_batch)
                loss = self.loss_fn(logits, y_batch)
                loss.backward()
                self.optimizer.step()

        return self.export_weights()

    def export_weights(self):
        """Return model parameters (moved to CPU for aggregation)."""
        return {k: v.cpu() for k, v in self.local_model.state_dict().items()}
