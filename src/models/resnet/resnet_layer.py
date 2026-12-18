import torch
import torch.nn as nn

from .residual_block import ResidualBlock
from .attention_block import AttentionBlock


class ResNetLayer(nn.Sequential):
    """ResNet Layer class that processes input tensors through a series of ResNet blocks, Attention blocks,
        Downsample layers, and Upsample layers.

    This layer is a nn.Sequential child class designed to process input tensors through a series of transformations and
    pass time embeddings to the ResNet blocks and text embeddings to the Attention blocks.
    """

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        x: torch.Tensor,
        time_embedding: torch.Tensor,
        text_embedding: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through the ResNet layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width).
            time_embedding (torch.Tensor): Time embedding passed to the ResNet blocks.
            text_embedding (torch.Tensor): Text embedding passed to the Attention blocks.
            text_mask (torch.Tensor, optional): Padding mask for the text embedding. Default is None.

        Returns:
            torch.Tensor: Output tensor after processing through the ResNet layer.
        """
        for block in self:
            if isinstance(block, ResidualBlock):
                x = block(x, time_embedding)
            elif isinstance(block, AttentionBlock):
                x = block(x, text_embedding, text_mask)
            else:
                x = block(x)
        return x
