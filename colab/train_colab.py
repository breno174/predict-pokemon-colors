"""
train_colab.py  —  Versão GPU (Google Colab)
=============================================
Treina a ColorizationNet com GPU.
Use junto com o notebook 'pokemon_colorization.ipynb'.

Diferenças em relação à versão CPU:
  - device: cuda
  - base_ch: 64 (arquitetura mais expressiva)
  - batch_size: 32
  - epochs: 150
  - Scheduler: CosineAnnealingLR
  - num_workers: 2

Uso (no Colab, após montar o Drive):
    !python colab/train_colab.py --epochs 150 --batch_size 32
"""

import argparse
import time
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Adiciona 'src/' ao path para importar os módulos
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dataset import PokemonDataset
from model   import ColorizationNet
from utils   import plot_loss_curve

# =============================================================================
# Configuração padrão (GPU Colab)
# =============================================================================

DEFAULT_EPOCHS     = 150
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR         = 1e-3
DEFAULT_BASE_CH    = 64    # Mais expressivo que a versão CPU (32)
CHECKPOINT_EVERY   = 10


def train(args):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR     = PROJECT_ROOT / "data"
    OUTPUT_DIR   = PROJECT_ROOT / "outputs"
    CKPT_DIR     = OUTPUT_DIR / "checkpoints"
    PLOT_DIR     = OUTPUT_DIR / "plots"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Dispositivo ──────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM disponível: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("  AVISO: CUDA nao disponivel - usando CPU.")
    print(f"  Dispositivo: {device}\n")

    # ── Dataset e DataLoader ─────────────────────────────────────────────────
    print("  Carregando dataset de treino...")
    train_dataset = PokemonDataset(DATA_DIR / "train", augment=True)
    train_loader  = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"  Amostras de treino: {len(train_dataset)}")
    print(f"  Batches por época:  {len(train_loader)}")

    # ── Modelo ───────────────────────────────────────────────────────────────
    model     = ColorizationNet(base_ch=args.base_ch).to(device)
    total_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parâmetros treináveis: {total_par:,}")

    # ── Loss, Optimizer e Scheduler ──────────────────────────────────────────
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    # ── Loop de treino ───────────────────────────────────────────────────────
    train_losses = []
    best_loss    = float("inf")

    print(f"\n{'='*60}")
    print(f"  Iniciando treino: {args.epochs} épocas | batch={args.batch_size} | lr={args.lr}")
    print(f"  Arquitetura: base_ch={args.base_ch}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            L  = batch["L"].to(device)
            AB = batch["AB"].to(device)

            optimizer.zero_grad()
            pred_AB = model(L)
            loss    = criterion(pred_AB, AB)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        scheduler.step()
        elapsed = time.time() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  Época [{epoch:3d}/{args.epochs}]  loss: {avg_loss:.6f}  lr: {current_lr:.2e}  ({elapsed:.1f}s)")

        # Salva melhor modelo
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "loss": best_loss, "args": vars(args)},
                CKPT_DIR / "best_model.pth"
            )

        # Checkpoint periódico
        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(),
                 "scheduler_state": scheduler.state_dict(),
                 "loss": avg_loss, "args": vars(args)},
                CKPT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            )

    print(f"\nTreino concluido! Melhor loss: {best_loss:.6f}")
    print(f"   Modelo: {CKPT_DIR / 'best_model.pth'}")
    plot_loss_curve(train_losses, PLOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Treino GPU (Colab) — Colorização de Pokémons")
    parser.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size",  type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",          type=float, default=DEFAULT_LR)
    parser.add_argument("--base_ch",     type=int,   default=DEFAULT_BASE_CH)
    parser.add_argument("--num_workers", type=int,   default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
