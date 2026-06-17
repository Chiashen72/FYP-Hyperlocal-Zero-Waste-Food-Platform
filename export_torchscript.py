import torch
import os
from src.models.food_model import FoodFreshnessClassifier

# Load the model skeleton
model = FoodFreshnessClassifier(base_model='mobilenet_v2', num_classes=2)
# Load the learned weights
model.load_state_dict(torch.load('results/checkpoints/mobilenet_v2_best.pth', map_location='cpu'))
model.eval()

# Convert to TorchScript via tracing
example_input = torch.rand(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example_input)

# Save the edge-ready version
save_path = 'results/checkpoints/mobilenet_v2_edge.pt'
traced_model.save(save_path)
print(f"Success! Compiled brain saved to {save_path}")
