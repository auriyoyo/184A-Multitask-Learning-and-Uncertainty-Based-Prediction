import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    """
    One-dimensional residual block inspired by Ribeiro et al. (2020).

    Each block:
      - Contains two convolutional layers.
      - Uses batch normalization and ReLU.
      - Uses dropout after nonlinearities.
      - Downsamples the temporal dimension by a factor of 4.
      - Uses a projection shortcut when dimensions change.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=16,
        stride=4,
        dropout=0.2
    ):
        super().__init__()

        # First convolution: downsample the ECG representation
        self.pad = nn.ConstantPad1d((7, 8), 0.0)
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=False
        )

        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        # Second convolution: preserve temporal dimension
        self.pad2 = nn.ConstantPad1d((7, 8), 0.0)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            bias=False
        )

        self.bn2 = nn.BatchNorm1d(out_channels)

        # Projection shortcut to match dimensions
        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False
            ),
            nn.BatchNorm1d(out_channels)
        )

        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(self.pad(x))
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        out = self.conv2(self.pad2(out))
        out = self.bn2(out)

        # Residual connection
        out = out + identity

        out = self.relu2(out)
        out = self.dropout2(out)

        return out


class ECGResNetBackbone(nn.Module):
    """
    Shared feature extractor based on the 1D ResNet
    architecture described by Ribeiro et al. (2020).
    """

    def __init__(
        self,
        input_channels=1,
        dropout=0.2
    ):
        super().__init__()

        # Initial convolution
        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                64,
                kernel_size=16,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Four residual blocks
        self.residual_blocks = nn.Sequential(
            ResidualBlock1D(64, 64, dropout=dropout),
            ResidualBlock1D(64, 64, dropout=dropout),
            ResidualBlock1D(64, 128, dropout=dropout),
            ResidualBlock1D(128, 128, dropout=dropout)
        )

        # Convert temporal feature maps into one feature vector
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.feature_dim = 128

    def forward(self, x):

        x = self.stem(x)
        x = self.residual_blocks(x)
        x = self.global_pool(x)

        x = torch.flatten(x, start_dim=1)

        return x
    

# Classifier that uses the ECGResNetBackbone to actually determine AF or NSR (baseline)
class ECGClassifier(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.backbone = ECGResNetBackbone(
            input_channels=1,
            dropout=0.2
        )

        self.classifier = nn.Linear(
            self.backbone.feature_dim,
            num_classes
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output



class MultiTaskECGResNet(nn.Module):
    """
    Multitask ECG classifier.

    Shared backbone:
        Extracts ECG features.

    AF head:
        Predicts atrial fibrillation.

    Quality head:
        Predicts Clean, N1, or N2 signal quality.

    Weights are initialized from scratch.
    """

    def __init__(
        self,
        input_channels=1,
        num_quality_classes=3,
        dropout=0.3
    ):
        super().__init__()

        self.backbone = ECGResNetBackbone(
            input_channels=input_channels,
            dropout=dropout
        )

        feature_dim = self.backbone.feature_dim

        # AF classification head
        self.af_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        # Signal quality classification head
        self.quality_head = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_quality_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model parameters from scratch."""

        for module in self.modules():

            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """
        Input:
            x: [batch_size, 1, 1000]

        Output:
            Dictionary containing:
                af_logits: [batch_size]
                quality_logits: [batch_size, 3]
        """

        features = self.backbone(x)

        af_logits = self.af_head(features).squeeze(-1)

        quality_logits = self.quality_head(features)

        return {
            "af_logits": af_logits,
            "quality_logits": quality_logits
        }


if __name__ == "__main__":

    # Example model for initial test
    model = MultiTaskECGResNet()

    dummy_input = torch.randn(32, 1, 1000)

    outputs = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("AF output shape:", outputs["af_logits"].shape)
    print("Quality output shape:", outputs["quality_logits"].shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Total parameters: {total_parameters:,}")
