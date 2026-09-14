"""
3D Dense U-Net architectures with attention, global-volume conditioning,
and optional spatial coordinate encoding.

Main stages:
1. Build reusable 3D normalization, attention, dense-layer, and transition blocks.
2. Construct a local Dense U-Net for volumetric reconstruction.
3. Optionally encode a global volume and integrate it through cross-attention.
4. Optionally provide normalized spatial coordinates to the local network.
5. Apply sinusoidal positional encodings to local and global feature volumes.

Input:
    3D image tensors with one or two image channels, optionally augmented
    with three normalized spatial coordinate channels, together with an
    optional global volume for global-conditioning models.

Output:
    Reconstructed 3D image tensors with one or two output channels,
    constrained to the [0, 1] range by a final sigmoid activation.

Usage:
    from model_densenet import DenseNet

    model = DenseNet(channels="H")

    output = model(input_tensor)

    Available model classes:
        DenseNet
        DenseNet_with_global
        DenseNet_Cord
        DenseNet_with_global_cord
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ============================================================
# Group Norm
# ============================================================
def get_group_norm(c, max_groups=8, min_channels_per_group=4):
    """Create GroupNorm with a valid number of groups for the channel count."""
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
    """Apply multi-head self-attention to flattened QKV feature maps."""

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """Compute scaled multi-head attention from concatenated QKV features."""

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
            "bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length)
        )

        return a.reshape(bs, -1, length)


class AttentionBlock3D(nn.Module):
    """Apply self-attention to a 3D feature volume."""

    def __init__(self, channels, n_heads=8):
        super().__init__()

        self.norm = get_group_norm(channels)
        assert (
            channels % n_heads == 0
        ), f"channels ({channels}) must be divisible by n_heads ({n_heads})"

        self.qkv = nn.Conv1d(channels, channels * 3, kernel_size=1)

        self.attention = QKVAttention(n_heads)

        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        """Compute residual self-attention over all spatial positions."""

        b, c, d, h, w = x.shape

        residual = x

        x = x.reshape(b, c, -1)

        h_attn = self.norm(x.reshape(b, c, d, h, w)).reshape(b, c, -1)

        qkv = self.qkv(h_attn)

        h_attn = self.attention(qkv)

        h_attn = self.proj_out(h_attn)

        h_attn = h_attn.reshape(b, c, d, h, w)

        return residual + h_attn


# ============================================================
# Dense Layer
# ============================================================
# Each layer:
# 1x1x1 Conv -> GroupNorm -> ELU -> 3x3x3 Conv -> GroupNorm -> ELU
class DenseLayer3D(nn.Module):
    """Apply two convolutions and concatenate the generated features with the input."""

    def __init__(self, in_channels, number_of_channels):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels, number_of_channels, kernel_size=1, bias=False
        )
        self.bn1 = get_group_norm(number_of_channels)
        self.act1 = nn.ELU(inplace=True)

        self.conv2 = nn.Conv3d(
            number_of_channels, number_of_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = get_group_norm(number_of_channels)
        self.act2 = nn.ELU(inplace=True)

    def forward(self, x):
        """Generate new features and concatenate them with the input features."""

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
    """Stack 3D dense layers with feature concatenation."""

    def __init__(self, in_channels, num_layers=5, number_of_channels=16):
        super().__init__()

        self.layers = nn.ModuleList()

        channels = in_channels

        for _ in range(num_layers):
            self.layers.append(DenseLayer3D(channels, number_of_channels))
            channels += number_of_channels

        self.out_channels = channels

    def forward(self, x):
        """Apply all dense layers sequentially."""
        for layer in self.layers:
            x = layer(x)
        return x


# ============================================================
# Down Transition Layer
# ============================================================
class TransitionDown3D(nn.Module):
    """Downsample a 3D feature volume by a factor of two."""

    def __init__(self, in_channels):
        super().__init__()

        self.transition = nn.Sequential(
            nn.Conv3d(
                in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False
            ),
            get_group_norm(in_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x):
        """Apply the downsampling transition."""
        return self.transition(x)


# ============================================================
# Up Transition Layer
# ============================================================
class TransitionUp3D(nn.Module):
    """Upsample a 3D feature volume by a factor of two."""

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
                bias=False,
            ),
            get_group_norm(out_channels),
            nn.ELU(inplace=True),
        )

    def forward(self, x):
        """Apply the upsampling transition."""
        return self.transition(x)


# ============================================================
# Dense U-Net 3D
# ============================================================
# Input:
# (B, C, 128, 128, 128)
class DenseNet(nn.Module):
    """3D Dense U-Net for local volumetric image reconstruction."""

    def __init__(
        self,
        channels,
        num_layers_per_block=5,
        num_dense_blocks=5,
        number_of_channels=16,
        n_heads=4,
    ):
        super().__init__()

        # Configure input and output channels for the selected modality.
        if channels == "H" or channels == "E" or channels == "image":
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
            in_channels, number_of_channels * 2, kernel_size=3, padding=1, bias=False
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_transitions = nn.ModuleList()

        channels = number_of_channels * 2

        self.skip_channels = []

        for _ in range(num_dense_blocks):

            block = DenseBlock3D(channels, num_layers_per_block, number_of_channels)

            channels = block.out_channels

            self.skip_channels.append(channels)

            self.down_blocks.append(block)

            self.down_transitions.append(TransitionDown3D(channels))

        # Bottleneck
        self.bottleneck = DenseBlock3D(
            channels, num_layers_per_block, number_of_channels
        )

        channels = self.bottleneck.out_channels

        self.attention = AttentionBlock3D(channels, n_heads)

        # Decoder
        self.up_transitions = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        reversed_skip_channels = self.skip_channels[::-1]

        for skip_ch in reversed_skip_channels:

            # Upsampling
            self.up_transitions.append(TransitionUp3D(channels, skip_ch))

            # Concatenation:
            # upsampled + skip connection
            in_ch = skip_ch + skip_ch  # concat(up + skip)

            block = DenseBlock3D(in_ch, num_layers_per_block, number_of_channels)

            self.up_blocks.append(block)

            channels = block.out_channels

        # Final Convolution
        self.final_conv = nn.Conv3d(channels, out_channels, kernel_size=1)

    def forward(self, x):
        """Run local encoder, bottleneck attention, decoder, and reconstruction."""

        # Initial features
        # print("Input:", x.shape)
        x = self.init_conv(x)
        # print("After init_conv:", x.shape)

        # Store skip connections
        skips = []

        # Encoder
        for i, (block, transition) in enumerate(
            zip(self.down_blocks, self.down_transitions)
        ):

            x = block(x)
            # print(f"After down_block {i}:", x.shape)

            skips.append(x)

            x = transition(x)
            # print(f"After down_transition {i}:", x.shape)

        # Bottleneck
        x = self.bottleneck(x)
        # print("After bottleneck:", x.shape)
        # Attention

        x = self.attention(x)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for i, (up, block, skip) in enumerate(
            zip(self.up_transitions, self.up_blocks, skips)
        ):

            x = up(x)
            # print(f"After up {i}:", x.shape)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)
            # print(f"After concat {i}:", x.shape)

            x = block(x)
            # print(f"After up_block {i}:", x.shape)

        # Final reconstruction
        x = self.final_conv(x)
        # print("After final_conv:", x.shape)

        return torch.sigmoid(x)  # bound to [0,1]


# ============================================================
# Global volume encoder
# ============================================================
class GVolEncoder(nn.Module):
    """Encode a global 3D volume into a compact feature representation."""

    def __init__(self, input_channels=3, out_channels=256):
        super().__init__()

        self.conv_stack = nn.Sequential(
            nn.Conv3d(input_channels, 32, 3, stride=2, padding=1),
            get_group_norm(32),
            nn.ELU(inplace=True),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            get_group_norm(64),
            nn.ELU(inplace=True),
            nn.Conv3d(64, 128, 3, stride=2, padding=1),
            get_group_norm(128),
            nn.ELU(inplace=True),
            nn.Conv3d(128, 256, 3, stride=2, padding=1),
            get_group_norm(256),
            nn.ELU(inplace=True),
            nn.Conv3d(256, out_channels, 3, stride=2, padding=1),
            get_group_norm(out_channels),
            nn.ELU(inplace=True),
        )

        self.adaptive_pool = nn.AdaptiveAvgPool3d((8, 8, 8))

    def forward(self, x):
        """Encode and spatially pool the global volume."""
        # print(f"bevore con{x.shape}")
        x = self.conv_stack(x)
        # print(f"after con{x.shape}")
        x = self.adaptive_pool(x)
        return x


# ============================================================
# Cross Attention Layer
# ============================================================
class CrossAttention3D(nn.Module):
    """Condition local 3D features on a separate global context volume."""

    def __init__(self, channels, context_channels, n_heads=8):
        super().__init__()
        self.n_heads = n_heads

        self.norm_q = get_group_norm(channels)
        self.norm_kv = get_group_norm(context_channels)

        assert channels % n_heads == 0, "channels must be divisible by n_heads"

        self.to_q = nn.Conv1d(channels, channels, kernel_size=1)
        self.to_kv = nn.Conv1d(context_channels, channels * 2, kernel_size=1)

        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x, context):
        """Apply multi-head cross-attention from local queries to global features."""
        b, c, d, h, w = x.shape
        _, _, cd, ch, cw = context.shape

        residual = x

        # Normalize local and global features before attention.
        x_norm = self.norm_q(x)
        c_norm = self.norm_kv(context)

        # Flatten spatial dimensions for attention computation.
        x_norm = x_norm.view(b, c, -1)
        c_norm = c_norm.view(b, context.shape[1], -1)

        # Build queries from local features and keys/values from global features.
        q = self.to_q(x_norm)
        kv = self.to_kv(c_norm)
        k, v = kv.chunk(2, dim=1)

        head_dim = c // self.n_heads
        scale = 1 / math.sqrt(math.sqrt(head_dim))

        # Reshape for multi-head attention.
        q = q.view(b * self.n_heads, head_dim, -1)
        k = k.view(b * self.n_heads, head_dim, -1)
        v = v.view(b * self.n_heads, head_dim, -1)

        # Calculate attention weights from local queries and global keys.
        weight = torch.einsum("bcn,bcm->bnm", q * scale, k * scale)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)

        # Apply attention weights to the global values.
        a = torch.einsum("bnm,bcm->bcn", weight, v)

        # Restore the original spatial shape and add the residual connection.
        a = a.reshape(b, c, -1)
        out = self.proj_out(a).reshape(b, c, d, h, w)

        return residual + out


# ============================================================
# Dense U-Net 3D with global information
# ============================================================
# Input:
# (B, C, 128, 128, 128) and (B,C+1,~256,~256,~256)
class DenseNet_with_global(nn.Module):
    """3D Dense U-Net conditioned on a separately encoded global volume."""

    def __init__(
        self,
        channels,
        num_layers_per_block=5,
        num_dense_blocks=5,
        number_of_channels=16,
        n_heads=4,
    ):
        super().__init__()

        # Configure input and output channels for the selected modality.
        if channels == "H" or channels == "E" or channels == "image":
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
            in_channels, number_of_channels * 2, kernel_size=3, padding=1, bias=False
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_transitions = nn.ModuleList()

        channels = number_of_channels * 2

        self.skip_channels = []

        for _ in range(num_dense_blocks):

            block = DenseBlock3D(channels, num_layers_per_block, number_of_channels)

            channels = block.out_channels

            self.skip_channels.append(channels)

            self.down_blocks.append(block)

            self.down_transitions.append(TransitionDown3D(channels))
        # Global volume encoder
        self.gvol_out_channels = 512
        self.gVol_encoder = GVolEncoder(
            input_channels=in_channels + 1, out_channels=self.gvol_out_channels
        )

        # Bottleneck
        self.bottleneck = DenseBlock3D(
            channels, num_layers_per_block, number_of_channels
        )

        channels = self.bottleneck.out_channels

        # self attention
        self.attention = AttentionBlock3D(channels, n_heads)
        # cross attention
        self.cross_attention = CrossAttention3D(
            channels=channels, context_channels=self.gvol_out_channels, n_heads=n_heads
        )
        # Decoder
        self.up_transitions = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        reversed_skip_channels = self.skip_channels[::-1]

        for i, skip_ch in enumerate(reversed_skip_channels):

            # Upsampling
            self.up_transitions.append(TransitionUp3D(channels, skip_ch))

            # Concatenation:
            # upsampled + skip connection
            in_ch = skip_ch + skip_ch  # concat(up + skip)

            block = DenseBlock3D(in_ch, num_layers_per_block, number_of_channels)

            self.up_blocks.append(block)
            # crossattention after first resblcok

            if i == 0:
                self.cross_attention_up1 = CrossAttention3D(
                    channels=block.out_channels,
                    context_channels=self.gvol_out_channels,
                    n_heads=n_heads + 1,
                )

            channels = block.out_channels

        # Final Convolution
        self.final_conv = nn.Conv3d(channels, out_channels, kernel_size=1)

    def forward(self, x, x_gVol):
        """Run local reconstruction while conditioning on global-volume features."""

        # Initial features
        # print("Input:", x.shape)
        x = self.init_conv(x)
        # print("After init_conv:", x.shape)

        # Store skip connections
        skips = []

        # Encoder
        for i, (block, transition) in enumerate(
            zip(self.down_blocks, self.down_transitions)
        ):

            x = block(x)
            # print(f"After down_block {i}:", x.shape)

            skips.append(x)

            x = transition(x)
            # print(f"After down_transition {i}:", x.shape)

        # Bottleneck
        x = self.bottleneck(x)
        # print("After bottleneck:", x.shape)
        # Self Attention
        x = self.attention(x)
        # Encode gloabl information
        global_features = self.gVol_encoder(x_gVol)

        # Cross-Attention
        x = self.cross_attention(x, global_features)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for i, (up, block, skip) in enumerate(
            zip(self.up_transitions, self.up_blocks, skips)
        ):

            x = up(x)
            # print(f"After up {i}:", x.shape)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)
            # print(f"After concat {i}:", x.shape)

            x = block(x)
            # print(f"After up_block {i}:", x.shape)
            # secodn crossattention

            if i == 0:
                x = self.cross_attention_up1(x, global_features)

        # Final reconstruction
        x = self.final_conv(x)
        # print("After final_conv:", x.shape)

        return torch.sigmoid(x)  # bound to [0,1]


# ============================================================
# Dense U-Net 3D with coordiantes
# ============================================================
# Input:
# (B, C, 128, 128, 128)
class DenseNet_Cord(nn.Module):
    """3D Dense U-Net augmented with normalized spatial coordinates."""

    def __init__(
        self,
        channels,
        num_layers_per_block=5,
        num_dense_blocks=5,
        number_of_channels=16,
        n_heads=4,
    ):
        super().__init__()

        # Configure input and output channels including three coordinate channels.
        if channels == "H" or channels == "E" or channels == "image":
            in_channels = 4
            out_channels = 1

        elif channels == "HE":
            in_channels = 5
            out_channels = 2

        else:
            raise ValueError(
                f"Invalid channels argument: {channels}. "
                f"Expected 'H', 'E', or 'HE'."
            )

        # Initial Convolution
        self.init_conv = nn.Conv3d(
            in_channels, number_of_channels * 2, kernel_size=3, padding=1, bias=False
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_transitions = nn.ModuleList()

        channels = number_of_channels * 2

        self.skip_channels = []

        for _ in range(num_dense_blocks):

            block = DenseBlock3D(channels, num_layers_per_block, number_of_channels)

            channels = block.out_channels

            self.skip_channels.append(channels)

            self.down_blocks.append(block)

            self.down_transitions.append(TransitionDown3D(channels))

        # Bottleneck
        self.bottleneck = DenseBlock3D(
            channels, num_layers_per_block, number_of_channels
        )

        channels = self.bottleneck.out_channels

        self.attention = AttentionBlock3D(channels, n_heads)

        # Decoder
        self.up_transitions = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        reversed_skip_channels = self.skip_channels[::-1]

        for skip_ch in reversed_skip_channels:

            # Upsampling
            self.up_transitions.append(TransitionUp3D(channels, skip_ch))

            # Concatenation:
            # upsampled + skip connection
            in_ch = skip_ch + skip_ch  # concat(up + skip)

            block = DenseBlock3D(in_ch, num_layers_per_block, number_of_channels)

            self.up_blocks.append(block)

            channels = block.out_channels

        # Final Convolution
        self.final_conv = nn.Conv3d(channels, out_channels, kernel_size=1)

    def forward(self, x):
        """Run the coordinate-aware local reconstruction network."""

        # Initial features
        # print("Input:", x.shape)
        x = self.init_conv(x)
        # print("After init_conv:", x.shape)

        # Store skip connections
        skips = []

        # Encoder
        for i, (block, transition) in enumerate(
            zip(self.down_blocks, self.down_transitions)
        ):

            x = block(x)
            # print(f"After down_block {i}:", x.shape)

            skips.append(x)

            x = transition(x)
            # print(f"After down_transition {i}:", x.shape)

        # Bottleneck
        x = self.bottleneck(x)
        # print("After bottleneck:", x.shape)
        # Attention

        x = self.attention(x)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for i, (up, block, skip) in enumerate(
            zip(self.up_transitions, self.up_blocks, skips)
        ):

            x = up(x)
            # print(f"After up {i}:", x.shape)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)
            # print(f"After concat {i}:", x.shape)

            x = block(x)
            # print(f"After up_block {i}:", x.shape)

        # Final reconstruction
        x = self.final_conv(x)
        # print("After final_conv:", x.shape)

        return torch.sigmoid(x)  # bound to [0,1]


# ============================================================
# Dense U-Net 3D with global information and coordiantes
# ============================================================
class SinusoidalPE3D(nn.Module):
    """Generate sinusoidal positional encodings for normalized 3D coordinates."""

    def __init__(self, out_channels):
        super().__init__()
        assert out_channels % 6 == 0, "Channels must be divisible by 6"
        self.num_frequencies = out_channels // 6

    def forward(self, coords):
        """
        Generate sinusoidal positional encodings from normalized 3D coordinates.

        Args:
            coords: Coordinate tensor with shape (B, 3, D, H, W) in [0, 1].

        Returns:
            Positional encoding with shape (B, out_channels, D, H, W).
        """
        B, C, D, H, W = coords.shape

        freq_bands = (
            2 ** torch.arange(self.num_frequencies, device=coords.device)
        ) * math.pi

        freq_bands = freq_bands.view(1, 1, -1, 1, 1, 1)

        coords_expanded = coords.unsqueeze(2)

        scaled = coords_expanded * freq_bands

        pe_sin = torch.sin(scaled)
        pe_cos = torch.cos(scaled)

        pe = torch.cat([pe_sin, pe_cos], dim=2)

        pe = pe.view(B, -1, D, H, W)

        return pe


def create_grid_from_bounds(z_min, z_max, y_min, y_max, x_min, x_max, size):
    """Create a normalized local coordinate grid from per-sample bounds."""

    B = z_min.shape[0]
    D, H, W = size

    z = torch.linspace(0, 1, D, device=z_min.device)[None, :, None, None]

    y = torch.linspace(0, 1, H, device=z_min.device)[None, None, :, None]

    x = torch.linspace(0, 1, W, device=z_min.device)[None, None, None, :]

    z = z_min[:, None, None, None] + z * (z_max - z_min)[:, None, None, None]

    y = y_min[:, None, None, None] + y * (y_max - y_min)[:, None, None, None]

    x = x_min[:, None, None, None] + x * (x_max - x_min)[:, None, None, None]

    zz = z.expand(B, D, H, W)
    yy = y.expand(B, D, H, W)
    xx = x.expand(B, D, H, W)

    return torch.stack([zz, yy, xx], dim=1)


def create_global_grid(size, batch_size, device):
    """Create a normalized global coordinate grid for a feature volume."""

    D, H, W = size

    z = torch.linspace(0, 1, D, device=device)
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)

    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")

    grid = torch.stack([zz, yy, xx], dim=0)

    return grid.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)


# ============================================================
# Input:
# (B, C, 128, 128, 128) and (B,C+1,~256,~256,~256)
# ============================================================
class DenseNet_with_global_cord(nn.Module):
    """3D Dense U-Net combining global-volume conditioning and coordinates."""

    def __init__(
        self,
        channels,
        num_layers_per_block=5,
        num_dense_blocks=5,
        number_of_channels=16,
        n_heads=4,
    ):
        super().__init__()

        # Store the selected image channel configuration for coordinate handling.
        self.channels = channels
        if channels == "H" or channels == "E" or channels == "image":
            in_channels = 4
            out_channels = 1

        elif channels == "HE":
            in_channels = 5
            out_channels = 2

        else:
            raise ValueError(
                f"Invalid channels argument: {channels}. "
                f"Expected 'H', 'E', or 'HE'."
            )

        # Initial Convolution
        self.init_conv = nn.Conv3d(
            in_channels, number_of_channels * 2, kernel_size=3, padding=1, bias=False
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_transitions = nn.ModuleList()

        channels = number_of_channels * 2

        self.skip_channels = []

        for _ in range(num_dense_blocks):

            block = DenseBlock3D(channels, num_layers_per_block, number_of_channels)

            channels = block.out_channels

            self.skip_channels.append(channels)

            self.down_blocks.append(block)

            self.down_transitions.append(TransitionDown3D(channels))
        # Global volume encoder
        self.gvol_out_channels = 512
        self.gVol_encoder = GVolEncoder(
            input_channels=in_channels - 2, out_channels=self.gvol_out_channels
        )

        # Bottleneck
        self.bottleneck = DenseBlock3D(
            channels, num_layers_per_block, number_of_channels
        )

        channels = self.bottleneck.out_channels

        # self attention
        self.attention = AttentionBlock3D(channels, n_heads)
        # cross attention
        self.cross_attention = CrossAttention3D(
            channels=channels, context_channels=self.gvol_out_channels, n_heads=n_heads
        )
        # positional encoding
        pe_channels = 192
        self.local_pe = SinusoidalPE3D(pe_channels)

        self.local_pe_proj = nn.Conv3d(pe_channels, channels, kernel_size=1)
        self.global_pe = SinusoidalPE3D(pe_channels)

        self.global_pe_proj = nn.Conv3d(pe_channels, self.gvol_out_channels, 1)
        # Decoder
        self.up_transitions = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        reversed_skip_channels = self.skip_channels[::-1]

        for i, skip_ch in enumerate(reversed_skip_channels):

            # Upsampling
            self.up_transitions.append(TransitionUp3D(channels, skip_ch))

            # Concatenation:
            # upsampled + skip connection
            in_ch = skip_ch + skip_ch  # concat(up + skip)

            block = DenseBlock3D(in_ch, num_layers_per_block, number_of_channels)

            self.up_blocks.append(block)
            # crossattention after first resblcok

            if i == 0:
                self.cross_attention_up1 = CrossAttention3D(
                    channels=block.out_channels,
                    context_channels=self.gvol_out_channels,
                    n_heads=n_heads + 1,
                )

                self.local_pe_proj_up1 = nn.Conv3d(
                    pe_channels, block.out_channels, kernel_size=1
                )

            channels = block.out_channels

        # Final Convolution
        self.final_conv = nn.Conv3d(channels, out_channels, kernel_size=1)

    def forward(self, x, x_gVol):
        """Run reconstruction using local coordinates and global context."""

        # Extract and preserve the coordinate bounds before feature extraction.
        # safe coordaintes for later
        if self.channels == "HE":
            coord = x[:, 2:5].clone()
        else:
            coord = x[:, 1:4].clone()
        z_min = coord[:, 0].amin(dim=(1, 2, 3))
        z_max = coord[:, 0].amax(dim=(1, 2, 3))

        y_min = coord[:, 1].amin(dim=(1, 2, 3))
        y_max = coord[:, 1].amax(dim=(1, 2, 3))

        x_min = coord[:, 2].amin(dim=(1, 2, 3))
        x_max = coord[:, 2].amax(dim=(1, 2, 3))

        # Initial features
        # print("Input:", x.shape)
        x = self.init_conv(x)
        # print("After init_conv:", x.shape)

        # Store skip connections
        skips = []

        # Encoder
        for i, (block, transition) in enumerate(
            zip(self.down_blocks, self.down_transitions)
        ):

            x = block(x)
            # print(f"After down_block {i}:", x.shape)

            skips.append(x)

            x = transition(x)
            # print(f"After down_transition {i}:", x.shape)

        # Bottleneck
        x = self.bottleneck(x)
        # print("After bottleneck:", x.shape)
        # Self Attention
        x = self.attention(x)
        # Encode global information
        global_features = self.gVol_encoder(x_gVol)

        # Add local positional encoding using the original coordinate bounds.
        local_coord = create_grid_from_bounds(
            z_min, z_max, y_min, y_max, x_min, x_max, size=x.shape[-3:]
        )
        local_pe = self.local_pe(local_coord)
        local_pe = self.local_pe_proj(local_pe)  # ensure right dimension

        x = x + local_pe
        global_coord = create_global_grid(
            global_features.shape[-3:], global_features.shape[0], global_features.device
        )
        global_pe = self.global_pe(global_coord)
        global_pe = self.global_pe_proj(global_pe)
        global_features = global_features + global_pe
        # Cross-Attention
        x = self.cross_attention(x, global_features)

        # Reverse skip connections
        skips = skips[::-1]

        # Decoder
        for i, (up, block, skip) in enumerate(
            zip(self.up_transitions, self.up_blocks, skips)
        ):

            x = up(x)
            # print(f"After up {i}:", x.shape)

            # U-Net skip connection
            x = torch.cat([x, skip], dim=1)
            # print(f"After concat {i}:", x.shape)

            x = block(x)
            # print(f"After up_block {i}:", x.shape)
            # secodn crossattention

            if i == 0:
                # Add positional encoding at the first decoder stage.
                local_coord = create_grid_from_bounds(
                    z_min, z_max, y_min, y_max, x_min, x_max, size=x.shape[-3:]
                )
                local_pe = self.local_pe(local_coord)
                local_pe = self.local_pe_proj_up1(local_pe)

                x = x + local_pe
                x = self.cross_attention_up1(x, global_features)

        # Final reconstruction
        x = self.final_conv(x)
        # print("After final_conv:", x.shape)

        return torch.sigmoid(x)  # bound to [0,1]
