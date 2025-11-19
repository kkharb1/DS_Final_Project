import torch
import os
from torch.utils.data import DataLoader, random_split

# Imports from utilities and core modules
from utilities.utils import (
    get_global_model,
    get_train_test_datasets,
    get_client_data_loaders,
    evaluate,
)
from core.NeuralModel import NeuralModel
from core.localClient import LocalClient
from core.fedServer import CoordinatorServer


def federated_training(
    num_clients=10,
    num_rounds=10,
    local_epochs=5,
    batch_size=64,
    save_path="./fed_learning.pth",
):
    """
    Federated Learning for MNIST classification.
    Clients train locally, server aggregates model updates.
    """

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load train and test datasets
    train_dataset = get_train_test_datasets(is_train=True)
    test_dataset = get_train_test_datasets(is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Split training data among clients
    data_per_client = len(train_dataset) // num_clients
    client_datasets = random_split(train_dataset, [data_per_client] * num_clients)
    client_loaders = get_client_data_loaders(client_datasets, batch_size)

    # Initialize global model and server
    global_model = NeuralModel().to(device)
    server = CoordinatorServer(global_model)

    # Initialize clients
    clients = []
    for i in range(num_clients):
        client = LocalClient(global_model, client_loaders[i], device, i)
        clients.append(client)

    # Save references for Level 3
    clients_data = {"clients": clients}
    torch.save(clients_data, "./local_clients_data.pth")

    # If model already exists → DO NOT train again
    if os.path.exists(save_path):
        print(f"Existing model found at {save_path}. Loading saved model...")
        global_model.load_state_dict(torch.load(save_path, map_location=device))
        return global_model

    # Start federated training (only once)
    for rnd in range(num_rounds):
        print(f"\nRound {rnd + 1}/{num_rounds}")

        client_parameters = []
        for idx, client in enumerate(clients):
            parameters = client.train_local(epochs=local_epochs)
            client_parameters.append(parameters)
            print(f"Client {idx + 1}/{num_clients} completed local training")

        # Aggregate parameters
        global_model = server.combine_parameters(client_parameters)

        # Evaluate
        test_loss, accuracy = evaluate(global_model, test_loader, device)
        print(f"Round {rnd + 1} - Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")

        # Sync models
        for client in clients:
            client.local_model.load_state_dict(global_model.state_dict())

    # Save model
    torch.save(global_model.state_dict(), save_path)
    print(f"Training complete. Final model saved to {save_path}")

    return global_model


# ==============================
#   MAIN EXECUTION (Fixed)
# ==============================

if __name__ == "__main__":
    print("Starting Federated Training (Level 2)...")

    # Train ONCE only
    model = federated_training()
    print("Federated model training completed successfully.")

    # Evaluate the final saved model (NO retraining)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    test_dataset = get_train_test_datasets(is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    loss, acc = evaluate(model, test_loader, device)
    print(f"Final Model Evaluation → Loss: {loss:.4f}, Accuracy: {acc:.2f}%")
