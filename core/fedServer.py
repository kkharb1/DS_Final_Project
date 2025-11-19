import torch
import copy
from utilities.attackutils import is_malicious  # updated folder name if utilities → helpers


class CoordinatorServer:
    """
    Coordinates the aggregation of model updates received from clients.
    Optionally applies security checks to filter out malicious updates.
    """

    def __init__(self, global_model):
        # Initialize with a reference to the shared global model
        self.global_model = global_model
        self.update_history = []

    def combine_parameters(self, client_updates, secure_mode=False):
        """
        Aggregate model parameters from multiple clients.

        Args:
            client_updates (list[dict]): State dictionaries from all clients.
            secure_mode (bool): If True, perform malicious update filtering.

        Returns:
            torch.nn.Module: A new global model with averaged parameters.
        """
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
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------
# import torch
# import copy
# from utilities.attackutils import is_malicious


# class CoordinatorServer:
#     """
#     Coordinates the aggregation of model updates received from clients.
#     Optionally applies security checks to filter out malicious updates.
#     """

#     def __init__(self, global_model):
#         # reference to global model
#         self.global_model = global_model
#         self.update_history = []

#     def combine_parameters(self, client_updates, secure_mode=False):
#         """
#         Aggregate model parameters from multiple clients.

#         Args:
#             client_updates (list[dict]): State dicts from clients.
#             secure_mode (bool): If True, filters malicious clients.

#         Returns:
#             torch.nn.Module: Updated global model
#         """

#         # -----------------------------
#         # 1. SECURE MODE (LEVEL 3)
#         # -----------------------------
#         if secure_mode:
#             print("Secure aggregation enabled… filtering malicious updates")
#             trusted = []
#             for update in client_updates:
#                 # Keep only non-malicious updates
#                 if not is_malicious(update, self.global_model):
#                     trusted.append(update)

#             # If ALL updates appear malicious, fall back to original
#             if len(trusted) == 0:
#                 print("WARNING: All updates flagged as malicious! Using all updates.")
#             else:
#                 client_updates = trusted

#         # -----------------------------
#         # 2. STANDARD FEDERATED AVERAGING (Levels 1, 2, 3)
#         # -----------------------------
#         averaged = {}

#         # For each parameter key (weights / biases)
#         for key in client_updates[0].keys():
#             # Stack tensors → mean
#             averaged[key] = torch.stack(
#                 [params[key] for params in client_updates]
#             ).mean(dim=0)

#         # Update global model
#         self.global_model.load_state_dict(averaged)

#         # Return a copy so clients don't accidentally modify global model
#         return copy.deepcopy(self.global_model)
