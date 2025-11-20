import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import os

# utility imports
from utilities.utils import (
    get_global_model,
    get_train_test_datasets,
    get_client_data_loaders,
    evaluate,
)

# model + client + server imports
from core.NeuralModel import NeuralModel
from core.localClient import LocalClient
from core.fedServer import CoordinatorServer

# malicious detection
from utilities.attackutils import is_malicious


def secure_federated_training(
    num_clients=10,
    num_rounds=10,
    local_epochs=5,
    batch_size=64,
    save_path="./secure_fed_learning.pth",
):
    """
    Secure Federated Learning for MNIST classification.
    Incorporates malicious client update detection.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # datasets
    train_dataset = get_train_test_datasets(is_train=True)
    test_dataset = get_train_test_datasets(is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # split dataset across clients
    data_per_client = len(train_dataset) // num_clients
    client_datasets = random_split(train_dataset, [data_per_client] * num_clients)
    client_loaders = get_client_data_loaders(client_datasets, batch_size)

    # initialize global model and server
    global_model = NeuralModel().to(device)
    server = CoordinatorServer(global_model)

    # initialize clients
    clients = []
    for cid in range(num_clients):
        client = LocalClient(global_model, client_loaders[cid], device, cid)
        clients.append(client)

    # save client data
    torch.save({"clients": clients}, "./secure_clients_data.pth")

    # if pre-trained model exists, load it
    if os.path.exists(save_path):
        print(f"Found existing model at {save_path}. Loading...")
        global_model.clients = clients
        return get_global_model(save_path=save_path, batch_size=batch_size)

    # federated training loop
    for rnd in range(num_rounds):
        print(f"\nRound {rnd + 1}/{num_rounds}")

        client_updates = []

        # local client updates
        for idx, client in enumerate(clients):
            updated_weights = client.train_local(epochs=local_epochs)
            client_updates.append(updated_weights)
            print(f"Client {idx + 1}/{num_clients} finished local training")

        # secure aggregation (filters malicious updates)
        global_model = server.combine_parameters(client_updates, secure_mode=True)

        # evaluate global model
        test_loss, accuracy = evaluate(global_model, test_loader, device)
        print(f"Round {rnd + 1} - Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")

        # sync global model to every client
        for client in clients:
            client.local_model.load_state_dict(global_model.state_dict())

    # save final secure model
    torch.save(global_model.state_dict(), save_path)
    print(f"Secure global model saved to {save_path}")

    return global_model



if __name__ == "__main__":
    print("Starting Secure Federated Training (Final Level 3)...")

    # run or load model
    model = secure_federated_training()
    print("Secure federated learning completed.")

    # load model for evaluation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluation_model = NeuralModel().to(device)
    evaluation_model.load_state_dict(
        torch.load("secure_fed_learning.pth", map_location=device)
    )

    # evaluate final model
    test_dataset = get_train_test_datasets(is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=64)
    test_loss, accuracy = evaluate(evaluation_model, test_loader, device)

    print(f"Pre-trained model - Test Loss: {test_loss:.4f}, Accuracy: {accuracy:.2f}%")
