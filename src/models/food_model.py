import torch
import torch.nn as nn
from torchvision import models
# Import the quantization-ready version
from torchvision.models.quantization import mobilenet_v2 as q_mobilenet_v2

class FoodFreshnessClassifier(nn.Module):
    def __init__(self, base_model='mobilenet_v2', num_classes=2, pretrained=True):
        super(FoodFreshnessClassifier, self).__init__()
        self.model_name = base_model
        
        if base_model == 'mobilenet_v2':
            # Use the official Quantization-Ready MobileNetV2
            # quantize=False means "start as Float32" (we optimize later)
            self.base_model = q_mobilenet_v2(pretrained=pretrained, quantize=False)
            
            # Update the classifier head to match our 2 classes (Fresh/Rotten)
            in_features = self.base_model.classifier[1].in_features
            self.base_model.classifier = nn.Sequential(
                nn.Dropout(p=0.2),
                nn.Linear(in_features, num_classes)
            )
            
        # Fallback for other models (ResNet etc. for benchmarking only)
        elif base_model == 'resnet50':
            self.base_model = models.resnet50(pretrained=pretrained)
            self.base_model.fc = nn.Linear(self.base_model.fc.in_features, num_classes)
        else:
             # Default to standard loading for others
            self.base_model = models.mobilenet_v2(pretrained=pretrained)
            self.base_model.classifier[1] = nn.Linear(self.base_model.classifier[1].in_features, num_classes)

    def forward(self, x):
        return self.base_model(x)
