"""
model.py
========
Arquiteturas CNN Encoder-Decoder para colorizacao de Pokemons.

Contem dois modelos:
  - ColorizationNet   (V1): saida 2 canais AB continuos, para MSE Loss
  - ColorizationNetV2 (V2): saida Q logits sobre bins de cor, para CrossEntropy Loss

Entrada : tensor L  de shape (B, 1, 96, 96)
"""

import torch
import torch.nn as nn

from color_bins import Q as DEFAULT_Q, N_BINS


# =============================================================================
# Bloco Convolucional basico
# =============================================================================

class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm -> ReLU (in-place)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# =============================================================================
# Bloco de Upsampling
# =============================================================================

class UpBlock(nn.Module):
    """ConvTranspose2d (x2) -> BatchNorm -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


# =============================================================================
# Encoder-Decoder base (compartilhado entre V1 e V2)
# =============================================================================

class _EncoderDecoder(nn.Module):
    """
    U-Net simplificada: Encoder (3 niveis) + Bottleneck + Decoder (3 niveis)
    com skip connections por concatenacao.

    Retorna a feature map final do decoder antes da camada de saida.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()

        # -- Encoder --
        self.enc1  = ConvBlock(1,          base_ch)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2  = ConvBlock(base_ch,    base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3  = ConvBlock(base_ch*2,  base_ch * 4)
        self.pool3 = nn.MaxPool2d(2)

        # -- Bottleneck --
        self.bottleneck = ConvBlock(base_ch*4, base_ch * 8)

        # -- Decoder --
        self.up3  = UpBlock(base_ch*8,   base_ch * 4)
        self.dec3 = ConvBlock(base_ch*8, base_ch * 4)

        self.up2  = UpBlock(base_ch*4,   base_ch * 2)
        self.dec2 = ConvBlock(base_ch*4, base_ch * 2)

        self.up1  = UpBlock(base_ch*2,   base_ch)
        self.dec1 = ConvBlock(base_ch*2, base_ch)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(L)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))

        # Decoder com skip connections
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return d1   # (B, base_ch, H, W)


# =============================================================================
# V1: Regressao (MSE) - modelo original
# =============================================================================

class ColorizationNet(nn.Module):
    """
    V1 - Saida: 2 canais AB continuos com Tanh.
    Loss: MSELoss.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.backbone = _EncoderDecoder(base_ch)
        self.output_conv = nn.Sequential(
            nn.Conv2d(base_ch, 2, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        features = self.backbone(L)
        return self.output_conv(features)   # (B, 2, H, W)


# =============================================================================
# V2: Classificacao (CrossEntropy) - novo modelo
# =============================================================================

class ColorizationNetV2(nn.Module):
    """
    V2 - Saida: Q logits sobre bins de cor (sem ativacao).
    Loss: CrossEntropyLoss com pesos de rebalanceamento.

    Na inferencia, os logits sao convertidos para AB continuo via
    softmax com temperatura + media ponderada dos centros dos bins.

    Parametros
    ----------
    base_ch : int
        Numero de filtros base. Default: 32 (CPU), 64 (GPU).
    num_bins : int
        Total de bins Q = N_BINS^2. Default: 400.
    """

    def __init__(self, base_ch: int = 32, num_bins: int = DEFAULT_Q):
        super().__init__()
        self.num_bins = num_bins
        self.backbone = _EncoderDecoder(base_ch)
        self.output_conv = nn.Conv2d(base_ch, num_bins, kernel_size=1)  # logits crus

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        """
        Retorna logits sobre bins de cor.

        Parametros
        ----------
        L : torch.Tensor, shape (B, 1, H, W)

        Retorna
        -------
        logits : torch.Tensor, shape (B, Q, H, W)
        """
        features = self.backbone(L)
        return self.output_conv(features)   # (B, Q, H, W)


# =============================================================================
# Teste rapido
# =============================================================================
if __name__ == "__main__":
    print("=== V1 (Regressao) ===")
    v1 = ColorizationNet(base_ch=32)
    p1 = sum(p.numel() for p in v1.parameters() if p.requires_grad)
    print(f"  Parametros: {p1:,}")
    dummy = torch.randn(4, 1, 96, 96)
    out1 = v1(dummy)
    print(f"  Entrada:  {dummy.shape}")
    print(f"  Saida V1: {out1.shape}  (2 canais AB)")

    print(f"\n=== V2 (Classificacao, Q={DEFAULT_Q}) ===")
    v2 = ColorizationNetV2(base_ch=32, num_bins=DEFAULT_Q)
    p2 = sum(p.numel() for p in v2.parameters() if p.requires_grad)
    print(f"  Parametros: {p2:,}")
    out2 = v2(dummy)
    print(f"  Saida V2: {out2.shape}  ({DEFAULT_Q} logits)")

    print("\nForward pass OK!")
