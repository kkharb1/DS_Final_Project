import torch
import copy
from utilities.attackutils import is_malicious  # updated folder name if utilities → helpers


class CoordinatorServer:
    

    def __init__(self, global_model):
        # Initialize with a reference to the shared global model
        self.global_model = global_model
        self.update_history = []

    def combine_parameters(self, client_updates, secure_mode=False):
        
        # Apply attack filtering if enabled
        if secure_mode:
            trusted_updates = []
            for update in client_updates:
                if not is_malicious(update, self.global_model):
                    trusted_updates.append(update)
            client_updates = trusted_updates

        # Average parameters across clients
        averaged_params = {}
        for key in client_updates[0].keys():
            averaged_params[key] = torch.stack(
                [params[key] for params in client_updates]
            ).mean(dim=0)

        # Update global model and return a deep copy
        self.global_model.load_state_dict(averaged_params)
        return copy.deepcopy(self.global_model)
