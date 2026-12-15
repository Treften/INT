
import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights

class CNNGRU3RNN(nn.Module):
    """
    CNN-GRU-3RNN:
      - ResNet18/34 as a feature extractor
      - Three independent two-layer GRU branches
      - Multi-level visual feature fusion
      - Frame-wise Valence/Arousal regression

    Input:  [B, T, C, H, W]
    Output: [B, T, output_size]
    """

    def __init__(
        self,
        depth=18,
        output_size=2,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        pretrained=False,
    ):
        super().__init__()

        # ResNet backbone
        if depth == 18:
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)

        elif depth == 34:
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            backbone = resnet34(weights=weights)

        else:
            raise ValueError(f"Unsupported ResNet depth: {depth}")

        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.pool = nn.AdaptiveAvgPool2d(1)

        gru_dropout = dropout if num_layers > 1 else 0.0

        # Low-level features: ResNet layer1 (64)
        self.gru_low = nn.GRU(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        # Mid-level features: ResNet layer2 (128)
        self.gru_mid = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        # High-level features: ResNet layer4 (512)
        self.gru_high = nn.GRU(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

        # Feature fusion
        self.dropout = nn.Dropout(dropout)

        self.regressor = nn.Linear(
            hidden_size * 3,
            output_size,
        )

    def forward(self, x):
        # Input: [B, T, C, H, W]
        if x.ndim != 5:
            raise ValueError(
                f"Expected [B,T,C,H,W], got {tuple(x.shape)}"
            )

        batch_size, seq_len, channels, height, width = x.shape

        # Process frames independently through CNN
        x = x.reshape(
            batch_size * seq_len,
            channels,
            height,
            width,
        )

        backbone = self.backbone

        # ResNet stem
        x = backbone.conv1(x)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)

        # Multi-level features
        low_features = backbone.layer1(x)

        mid_features = backbone.layer2(
            low_features
        )

        x = backbone.layer3(mid_features)

        high_features = backbone.layer4(x)

        # Global average pooling and restore temporal dimension
        def to_sequence(features):
            features = self.pool(features)
            features = features.flatten(1)

            return features.reshape(
                batch_size,
                seq_len,
                -1,
            )

        low_features = to_sequence(low_features)
        mid_features = to_sequence(mid_features)
        high_features = to_sequence(high_features)

        # Three independent recurrent branches
        low_out, _ = self.gru_low(low_features)
        mid_out, _ = self.gru_mid(mid_features)
        high_out, _ = self.gru_high(high_features)

        # Concatenate recurrent outputs
        fused = torch.cat(
            [low_out, mid_out, high_out],
            dim=-1,
        )

        fused = self.dropout(fused)

        # Frame-wise regression
        output = self.regressor(fused)

        return output
    
class CNN3D(nn.Module):
    def __init__(self, in_channels=3, output_size=2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Linear(256, output_size)
        
    def forward(self, x):
        #print("3D input:", x.shape)
        x = self.features(x)
        #print("3D features:", x.shape)
        x = x.mean(dim=(-1, -2)).transpose(1, 2)
        x = self.head(x)
        #print("3D output:", x.shape)
        return x.reshape(-1, x.shape[-1])


# class ResidualBlock3D(nn.Module):
#     def __init__(self, in_channels, out_channels, dropout=0.0):
#         super().__init__()

#         self.conv1 = nn.Conv3d(
#             in_channels, out_channels, kernel_size=3,
#             padding=1, bias=False
#         )
#         self.bn1 = nn.BatchNorm3d(out_channels)

#         self.conv2 = nn.Conv3d(
#             out_channels, out_channels, kernel_size=3,
#             padding=1, bias=False
#         )
#         self.bn2 = nn.BatchNorm3d(out_channels)

#         self.shortcut = nn.Sequential(
#             nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
#             nn.BatchNorm3d(out_channels)
#         ) if in_channels != out_channels else nn.Identity()

#         self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
#         self.relu = nn.ReLU(inplace=True)

#     def forward(self, x):
#         identity = self.shortcut(x)

#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out = self.dropout(out)

#         return self.relu(out + identity)


# class CNN3D(nn.Module):
#     def __init__(self, in_channels=3, output_size=2, dropout=0.2):
#         super().__init__()

#         self.features = nn.Sequential(
#             ResidualBlock3D(in_channels, 32),
#             nn.MaxPool3d((1, 2, 2)),

#             ResidualBlock3D(32, 64),
#             nn.MaxPool3d((1, 2, 2)),

#             ResidualBlock3D(64, 128, dropout=dropout),
#             nn.MaxPool3d((1, 2, 2)),

#             ResidualBlock3D(128, 128, dropout=dropout),
#         )

#         self.head = nn.Linear(128, output_size)

#     def forward(self, x):
#         x = self.features(x)
#         x = x.mean(dim=(-1, -2)).transpose(1, 2)
#         x = self.head(x)
#         return x.reshape(-1, x.shape[-1])


class CNNNet(nn.Module):
    def __init__(
        self,
        num_classes,
        depth,
        data_size,
        emb_name=None,
        pretrain_weight=None,
        mode="ResNet",
        in_channels=3,
        pretrained=False,
        gru_hidden_size=128,
        gru_layers=2,
        gru_dropout=0.2,
    ):
        super().__init__()

        if mode in ("CNNGRU3RNN", "CNN_GRU_3RNN"):
            mode = "CNN-GRU-3RNN"

        self.mode = mode

        if mode == "CNN3D":

            self.net = CNN3D(
                in_channels=in_channels,
                output_size=num_classes,
            )

        elif mode == "CNN-GRU-3RNN":

            self.net = CNNGRU3RNN()

            if pretrain_weight:
                load_compatible_weights(
                    self.net.backbone,
                    pretrain_weight,
                )

        elif mode == "ResNet":

            if depth == 18:
                weights = (
                    ResNet18_Weights.DEFAULT
                    if pretrained and not pretrain_weight
                    else None
                )
                net = resnet18(weights=weights)

            elif depth == 34:
                weights = (
                    ResNet34_Weights.DEFAULT
                    if pretrained and not pretrain_weight
                    else None
                )
                net = resnet34(weights=weights)

            else:
                raise ValueError(
                    f"Unsupported ResNet depth: {depth}"
                )

            net.fc = nn.Linear(
                net.fc.in_features,
                num_classes,
            )

            if pretrain_weight:
                load_compatible_weights(
                    net,
                    pretrain_weight,
                )

            self.net = net

        else:
            raise ValueError(
                f"Unsupported network type: {mode}"
            )

    def forward(self, data):

        if data.ndim == 5:

            if self.mode == "CNN3D":

                # [B,H,D,W,C] -> [B,C,D,H,W]
                data = data.permute(
                    0, 4, 2, 1, 3
                ).contiguous()

            else:

                # [B,H,D,W,C] -> [B,D,C,H,W]
                data = data.permute(
                    0, 2, 4, 1, 3
                ).contiguous()

                if self.mode == "ResNet":

                    if data.shape[1] != 1:
                        raise ValueError(
                            f"ResNet expects depth=1, "
                            f"got depth={data.shape[1]}"
                        )

                    data = data.squeeze(1)

        elif data.ndim == 4:

            # [B,H,W,C] -> [B,C,H,W]
            data = data.permute(
                0, 3, 1, 2
            ).contiguous()

            if self.mode == "CNN3D":
                data = data.unsqueeze(2)

            elif self.mode == "CNN-GRU-3RNN":
                data = data.unsqueeze(1)

        else:
            raise ValueError(
                f"Unsupported input shape: {tuple(data.shape)}"
            )

        output = self.net(data)

        # [B,T,2] -> [B*T,2]
        if output.ndim == 3:
            output = output.reshape(
                -1,
                output.shape[-1],
            )

        return output
