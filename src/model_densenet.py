import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import math

# ============================================================
# Group Norm
# ============================================================
def get_group_norm(c, max_groups=8, min_channels_per_group=4):
    groups = min(max_groups, c // min_channels_per_group)

    if groups < 1:
        groups = 1

    while groups > 1 and c % groups != 0:
        groups -= 1

    return nn.GroupNorm(groups, c)
# ============================================================
# Attention Layer
# ============================================================
class QKVAttention(nn.Module):

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):

        bs, width, length = qkv.shape

        assert width % (3 * self.n_heads) == 0

        ch = width // (3 * self.n_heads)

        q, k, v = qkv.chunk(3, dim=1)

        scale = 1 / math.sqrt(math.sqrt(ch))

        weight = torch.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )

        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)

        a = torch.einsum(
            "bts,bcs->bct",
            weight,
            v.reshape(bs * self.n_heads, ch, length)
        )

        return a.reshape(bs, -1, length)
class AttentionBlock3D(nn.Module):

    def __init__(self, channels, n_heads=8):
        super().__init__()

        self.norm = get_group_norm(channels)
        assert channels % n_heads == 0, (f"channels ({channels}) must be divisible by n_heads ({n_heads})")

        self.qkv = nn.Conv1d(
            channels,
            channels * 3,
            kernel_size=1
        )

        self.attention = QKVAttention(n_heads)

        self.proj_out = nn.Conv1d(
            channels,
            channels,
            kernel_size=1
        )

    def forward(self, x):

        b, c, d, h, w = x.shape

        residual = x

        x = x.reshape(b, c, -1)

        h_attn = self.norm(
            x.reshape(b, c, d, h, w)
        ).reshape(b, c, -1)

        qkv = self.qkv(h_attn)

        h_attn = self.attention(qkv)

        h_attn = self.proj_out(h_attn)

        h_attn = h_attn.reshape(b, c, d, h, w)

        return residual + h_attn
# ============================================================
# Dense Layer
# ============================================================
# Each layer:
# 1x1x1 Conv -> BN -> ELU -> 3x3x3 Conv -> BN -> ELU
# ============================================================

class DenseLayer3D(nn.Module):

    def __init__(self, in_channels,number_of_channels):
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, number_of_channels, kernel_size=1, bias=False)
        self.bn1 = get_group_norm(number_of_channels)
        self.act1 = nn.ELU(inplace=True)

        self.conv2 = nn.Conv3d(number_of_channels, number_of_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = get_group_norm(number_of_channels)
        self.act2 = nn.ELU(inplace=True)

    def forward(self, x):

        new_features = self.conv1(x)
        new_features = self.bn1(new_features.float())
        new_features = self.act1(new_features)

        new_features = self.conv2(new_features)
        new_features = self.bn2(new_features.float())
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

            get_group_norm(in_channels),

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
                output_padding=1,
                bias=False
            ),

            get_group_norm(out_channels),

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
        number_of_channels=16,
        n_heads=4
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


        self.attention = AttentionBlock3D(
            channels,
            n_heads
        )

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
        #print("Input:", x.shape)
        x = self.init_conv(x)
        #print("After init_conv:", x.shape)

        # Store skip connections
        skips = []

        # Encoder
        for i, (block, transition) in enumerate(zip(
            self.down_blocks,
            self.down_transitions
        )):

            x = block(x)
            #print(f"After down_block {i}:", x.shape)

            skips.append(x)

            x = transition(x)
            #print(f"After down_transition {i}:", x.shape)

        # Bottleneck
        x = self.bottleneck(x)
        #print("After bottleneck:", x.shape)
        #Attention
        
        x = self.attention(x)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for i, (up, block, skip) in enumerate(zip(
            self.up_transitions,
            self.up_blocks,
            skips
        )):

            x = up(x)
            #print(f"After up {i}:", x.shape)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)
            #print(f"After concat {i}:", x.shape)

            x = block(x)
            #print(f"After up_block {i}:", x.shape)

        # Final reconstruction
        x = self.final_conv(x)
        #print("After final_conv:", x.shape)

        return torch.sigmoid(x)  # bound to [0,1]

