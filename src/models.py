import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["custom_cnn", "mobilenet_v2", "resnet50"]


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, num_classes=2, pretrained=True):
    if name == "custom_cnn":
        return CustomCNN(num_classes)
    if name == "mobilenet_v2":
        weights = (
            models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        )
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.last_channel, num_classes)
        )
        return model
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes)
        )
        return model
    raise ValueError("Unknown model: " + name)


def cam_layer(model, name):
    if name == "custom_cnn":
        return model.features[-1]
    if name == "mobilenet_v2":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    raise ValueError("Unknown model: " + name)
