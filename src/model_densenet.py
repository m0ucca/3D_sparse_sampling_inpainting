import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Dense Layer
# ============================================================
# Each layer:
# BN -> ELU -> 1x1x1 Conv -> BN -> ELU -> 3x3x3 Conv
# ============================================================

class DenseLayer3D(nn.Module):

    def __init__(self, in_channels,number_of_channels):
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, number_of_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(number_of_channels)
        self.act1 = nn.ELU(inplace=True)

        self.conv2 = nn.Conv3d(number_of_channels, number_of_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(number_of_channels)
        self.act2 = nn.ELU(inplace=True)

    def forward(self, x):

        new_features = self.conv1(x)
        new_features = self.bn1(new_features)
        new_features = self.act1(new_features)

        new_features = self.conv2(new_features)
        new_features = self.bn2(new_features)
        new_features = self.act2(new_features)

        x = torch.cat([x, new_features], dim=1)
        return x


# ============================================================
# Dense Block
# ============================================================
class DenseBlock3D(nn.Module):

    def __init__(self, in_channels, num_layers=5,number_of_channels=16):
        super().__init__()

        self.layers = nn.ModuleList()

        channels = in_channels

        for _ in range(num_layers):
            self.layers.append(DenseLayer3D(channels, number_of_channels))
            channels += number_of_channels

        self.out_channels = channels

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

# ============================================================
# Down Transition Layer
# ============================================================
class TransitionDown3D(nn.Module):

    def __init__(self, in_channels):
        super().__init__()

        self.transition = nn.Sequential(
            nn.Conv3d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False),

            nn.BatchNorm3d(in_channels),

            nn.ELU(inplace=True)
            )

    def forward(self, x):
        return self.transition(x)
# ============================================================
# Up Transition Layer
# ============================================================
class TransitionUp3D(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.transition = nn.Sequential(
            nn.ConvTranspose3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm3d(out_channels),

            nn.ELU(inplace=True),
        )

    def forward(self, x):
        return self.transition(x)


# ============================================================
# Dense U-Net 3D
# ============================================================
# Input:
# (B, C, 128, 128, 128)
# ============================================================

class DenseNet(nn.Module):

    def __init__(
        self,
        channels,
        num_layers_per_block=5,
        num_dense_blocks=5,
        number_of_channels=16
    ):
        super().__init__()

        # Channel configuration
        if channels == "H" or channels == "E":
            in_channels = 1
            out_channels = 1

        elif channels == "HE":
            in_channels = 2
            out_channels = 2

        else:
            raise ValueError(
                f"Invalid channels argument: {channels}. "
                f"Expected 'H', 'E', or 'HE'."
            )


        # Initial Convolution
        self.init_conv = nn.Conv3d(
            in_channels,
            number_of_channels*2,
            kernel_size=3,
            padding=1,
            bias=False
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_transitions = nn.ModuleList()

        channels = number_of_channels*2

        self.skip_channels = []

        for _ in range(num_dense_blocks):

            block = DenseBlock3D(
                channels,
                num_layers_per_block,
                number_of_channels
            )

            channels = block.out_channels

            self.skip_channels.append(channels)

            self.down_blocks.append(block)

            self.down_transitions.append(
                TransitionDown3D(channels)
            )

        # Bottleneck
        self.bottleneck = DenseBlock3D(
            channels,
            num_layers_per_block,
            number_of_channels     
        )

        channels = self.bottleneck.out_channels

        # Decoder
        self.up_transitions = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        reversed_skip_channels = self.skip_channels[::-1]

        for skip_ch in reversed_skip_channels:

            # Upsampling
            self.up_transitions.append(
                TransitionUp3D(
                    channels,
                    skip_ch
                )
            )

            # Concatenation:
            # upsampled + skip connection
            in_ch = skip_ch + skip_ch   # concat(up + skip)

            block = DenseBlock3D(
                in_ch,
                num_layers_per_block,
                number_of_channels
            )

            self.up_blocks.append(block)

            channels = block.out_channels

        # Final Convolution 
        self.final_conv = nn.Conv3d(
            channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Initial features
        x = self.init_conv(x)

        # Store skip connections
        skips = []

        # Encoder
        for block, transition in zip(
            self.down_blocks,
            self.down_transitions
        ):

            x = block(x)

            skips.append(x)

            x = transition(x)

        # Bottleneck

        x = self.bottleneck(x)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for up, block, skip in zip(
            self.up_transitions,
            self.up_blocks,
            skips
        ):

            x = up(x)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)

            x = block(x)

        # Final reconstruction
        x = self.final_conv(x)

        return torch.sigmoid(x) #bound to [0,1]

