import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os

# Import helper functions and model
from utilities.utils import (
    get_train_test_datasets,
    preprocess_image,
    visualize_image,
    predict_digit,
)
from core.NeuralModel import NeuralModel


def train(model, train_loader, device, epochs=10, learning_rate=0.001):
    """
    Train the NeuralModel on MNIST data for a given number of epochs.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward + backward + optimize
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {running_loss / len(train_loader):.4f}")
    print("Training completed successfully!")
    return model


def evaluate(model, test_loader, device):
    """
    Evaluate model accuracy on the MNIST test dataset.
    """
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy


def main(pretrained=False, batch_size=64, save_path="mnist_cnn.pth"):
    """
    Main pipeline for MNIST training and evaluation.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets and create loaders
    train_dataset = get_train_test_datasets(is_train=True)
    test_dataset = get_train_test_datasets(is_train=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = NeuralModel().to(device)

    # Load pre-trained model if specified
    if pretrained and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
        print("Loaded pre-trained model parameters.")
    else:
        model = train(model, train_loader, device)
        torch.save(model.state_dict(), save_path)
        print(f"Model parameters saved to {save_path}.")

    # Evaluate on test data
    evaluate(model, test_loader, device)
    return model


if __name__ == "__main__":
    # Run main with pre-trained weights if available
    model = main(pretrained=os.path.exists("mnist_cnn.pth"))
    print(f"Model Type: {type(model)}")

    # Test prediction on a sample image
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_path = "images/9.png"  # Example image
    image_tensor = preprocess_image(image_path)
    visualize_image(image_tensor)
    predicted_digit = predict_digit(image_tensor, model, device)
    print(f"Predicted Digit: {predicted_digit}")
