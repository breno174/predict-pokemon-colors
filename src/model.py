"""
model.py
========
Define a arquitetura CNN Encoder-Decoder para colorização de Pokémons.

Entrada : tensor L  de shape (B, 1, 96, 96)   — canal de luminosidade
Saída   : tensor AB de shape (B, 2, 96, 96)   — canais de cor (A e B)

A rede é uma U-Net simplificada:
  - Encoder com MaxPooling (downsampling)
  - Decoder com ConvTranspose2d (upsampling)
  - Skip connections entre encoder e decoder (soma elementar)
  - Ativação Tanh na saída (valores em [-1, 1], consistente com normalização dos canais AB)

Versão: leve (CPU-friendly) — poucos filtros por camada.
"""

import torch
import torch.nn as nn


# =============================================================================
# Bloco Convolucional básico
# =============================================================================

class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU (in-place)."""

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
    """ConvTranspose2d (×2) → BatchNorm → ReLU."""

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
# Encoder-Decoder com Skip Connections (U-Net simplificada)
# =============================================================================

class ColorizationNet(nn.Module):
    """
    CNN Encoder-Decoder para colorização no espaço LAB.

    Parâmetros
    ----------
    base_ch : int
        Número de filtros na primeira camada do encoder.
        Padrão: 32 (versão CPU leve).
        Para GPU/Colab, use 64 ou 128.
    """

    def __init__(self, base_ch: int = 32):
        super().__init__()

        # ── Encoder ──────────────────────────────────────────────────────────
        # Entrada: (B, 1, 96, 96)
        self.enc1 = ConvBlock(1,          base_ch)      # → (B, 32, 96, 96)
        self.pool1 = nn.MaxPool2d(2)                    # → (B, 32, 48, 48)

        self.enc2 = ConvBlock(base_ch,    base_ch * 2)  # → (B, 64, 48, 48)
        self.pool2 = nn.MaxPool2d(2)                    # → (B, 64, 24, 24)

        self.enc3 = ConvBlock(base_ch*2,  base_ch * 4)  # → (B, 128, 24, 24)
        self.pool3 = nn.MaxPool2d(2)                    # → (B, 128, 12, 12)

        # ── Bottleneck ───────────────────────────────────────────────────────
        self.bottleneck = ConvBlock(base_ch*4, base_ch * 8)  # → (B, 256, 12, 12)

        # ── Decoder ──────────────────────────────────────────────────────────
        self.up3   = UpBlock(base_ch*8,   base_ch * 4)  # → (B, 128, 24, 24)
        self.dec3  = ConvBlock(base_ch*8, base_ch * 4)  # skip: 128+128 → 128

        self.up2   = UpBlock(base_ch*4,   base_ch * 2)  # → (B, 64, 48, 48)
        self.dec2  = ConvBlock(base_ch*4, base_ch * 2)  # skip: 64+64 → 64

        self.up1   = UpBlock(base_ch*2,   base_ch)      # → (B, 32, 96, 96)
        self.dec1  = ConvBlock(base_ch*2, base_ch)      # skip: 32+32 → 32

        # ── Cabeça de saída ──────────────────────────────────────────────────
        self.output_conv = nn.Sequential(
            nn.Conv2d(base_ch, 2, kernel_size=1),        # → (B, 2, 96, 96)
            nn.Tanh(),                                   # valores em [-1, 1]
        )

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        """
        Parâmetros
        ----------
        L : torch.Tensor, shape (B, 1, H, W)
            Canal de luminosidade normalizado em [-1, 1].

        Retorna
        -------
        AB : torch.Tensor, shape (B, 2, H, W)
            Canais A e B previstos, em [-1, 1].
        """
        # Encoder
        e1 = self.enc1(L)          # (B, 32, 96, 96)
        e2 = self.enc2(self.pool1(e1))   # (B, 64, 48, 48)
        e3 = self.enc3(self.pool2(e2))   # (B, 128, 24, 24)

        # Bottleneck
        b  = self.bottleneck(self.pool3(e3))  # (B, 256, 12, 12)

        # Decoder com skip connections (concatenação)
        d3 = self.up3(b)                       # (B, 128, 24, 24)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))  # (B, 128, 24, 24)

        d2 = self.up2(d3)                      # (B, 64, 48, 48)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))  # (B, 64, 48, 48)

        d1 = self.up1(d2)                      # (B, 32, 96, 96)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))  # (B, 32, 96, 96)

        return self.output_conv(d1)            # (B, 2, 96, 96)


# =============================================================================
# Teste rápido
# =============================================================================
if __name__ == "__main__":
    model = ColorizationNet(base_ch=32)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parâmetros treináveis: {total_params:,}")

    dummy_input = torch.randn(4, 1, 96, 96)  # batch de 4 imagens
    output = model(dummy_input)
    print(f"Entrada : {dummy_input.shape}")
    print(f"Saída   : {output.shape}")
    print(f"Intervalo da saída: [{output.min():.3f}, {output.max():.3f}]")
    print("Forward pass OK!")
