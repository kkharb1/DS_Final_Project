import torch
from core.NeuralModel import NeuralModel
from utilities.utils import preprocess_image, visualize_image, predict_digit

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Change this image path to test different images
image_path = "images/2.png"

# Preprocess and visualize image
image_tensor = preprocess_image(image_path)
visualize_image(image_tensor)

# Load trained model
model = NeuralModel()
model.load_state_dict(torch.load("federated_learning.pth", map_location=device))
model.to(device)

# Predict digit
predicted_digit = predict_digit(image_tensor, model, device)
print(f"Predicted Digit: {predicted_digit}")
