import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralModel(nn.Module):
    """
    Convolutional Neural Model for MNIST digit classification.
    Functionally identical to the original NeuralNetwork implementation.
    """

    def __init__(self):
        super(NeuralModel, self).__init__()

        # Convolutional layers for feature extraction
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully connected layers for classification
        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.drop1 = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(128, 64)
        self.drop2 = nn.Dropout(p=0.5)
        self.fc3 = nn.Linear(64, 10)

        # Used to store client references in federated settings
        self.clients = []

    def forward(self, x):
        # Convolution + activation + pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten before dense layers
        x = x.view(-1, 32 * 5 * 5)

        # Fully connected layers with dropout regularization
        x = F.relu(self.fc1(x))
        x = self.drop1(x)
        x = F.relu(self.fc2(x))
        x = self.drop2(x)
        x = self.fc3(x)
        return x
