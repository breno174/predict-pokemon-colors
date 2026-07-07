"""
train_colab.py -- Versao GPU (Google Colab)
=============================================
Treina a ColorizationNetV2 com GPU.

Diferencas em relacao a versao CPU:
  - device: cuda
  - base_ch: 64
  - batch_size: 32
  - epochs: 150
  - Scheduler: CosineAnnealingLR
  - num_workers: 2
"""

import argparse
import time
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dataset    import PokemonDataset
from model      import ColorizationNetV2
from color_bins import compute_class_weights, N_BINS, IGNORE_INDEX
from color_groups import print_color_group_counts
from utils      import plot_loss_curve

# =============================================================================
# Configuracao padrao (GPU Colab)
# =============================================================================

DEFAULT_EPOCHS     = 150
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR         = 1e-3
DEFAULT_BASE_CH    = 64
DEFAULT_N_BINS     = N_BINS
CHECKPOINT_EVERY   = 10


def train(args):
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR     = PROJECT_ROOT / "data"
    OUTPUT_DIR   = PROJECT_ROOT / "outputs"
    CKPT_DIR     = OUTPUT_DIR / "checkpoints"
    PLOT_DIR     = OUTPUT_DIR / "plots"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    num_bins = args.n_bins ** 2

    # -- Dispositivo --
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("  AVISO: CUDA nao disponivel - usando CPU.")
    print(f"  Dispositivo: {device}\n")

    # -- Dataset e DataLoader --
    print("  Carregando dataset de treino...")
    train_dataset = PokemonDataset(DATA_DIR / "train", augment=True, n_bins=args.n_bins)
    color_group_ids = train_dataset.get_color_group_ids()
    print_color_group_counts(color_group_ids)

    sampler = None
    shuffle = True
    if args.balance_color_groups:
        sampler = WeightedRandomSampler(
            weights=train_dataset.get_color_group_sample_weights(),
            num_samples=len(train_dataset),
            replacement=True,
        )
        shuffle = False
        print("  Balanceamento por grupos de cor: ligado")
    else:
        print("  Balanceamento por grupos de cor: desligado")

    train_loader  = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"  Amostras: {len(train_dataset)}  |  Batches: {len(train_loader)}")
    print(f"  N_BINS={args.n_bins}, Q={num_bins}")

    # -- Modelo --
    model     = ColorizationNetV2(base_ch=args.base_ch, num_bins=num_bins).to(device)
    total_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parametros treinaveis: {total_par:,}")

    # -- Pesos de rebalanceamento --
    class_weights = compute_class_weights(train_dataset, n_bins=args.n_bins).to(device)

    # -- Loss, Optimizer, Scheduler --
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    # -- Loop de treino --
    train_losses = []
    best_loss    = float("inf")

    print(f"\n{'='*60}")
    print(f"  Treino V2 (classificacao): {args.epochs} epocas | batch={args.batch_size}")
    print(f"  base_ch={args.base_ch} | n_bins={args.n_bins} (Q={num_bins})")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for batch in train_loader:
            L       = batch["L"].to(device)
            AB_bins = batch["AB_bins"].to(device)

            optimizer.zero_grad()
            logits = model(L)
            loss   = criterion(logits, AB_bins)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        scheduler.step()
        elapsed = time.time() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"  Epoca [{epoch:3d}/{args.epochs}]  loss: {avg_loss:.6f}  lr: {current_lr:.2e}  ({elapsed:.1f}s)")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "loss": best_loss, "model_version": "v2",
                 "args": {"base_ch": args.base_ch, "n_bins": args.n_bins,
                          "num_bins": num_bins,
                          "balance_color_groups": args.balance_color_groups}},
                CKPT_DIR / "best_model.pth"
            )

        if epoch % CHECKPOINT_EVERY == 0:
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "optimizer_state": optimizer.state_dict(),
                 "scheduler_state": scheduler.state_dict(),
                 "loss": avg_loss, "model_version": "v2",
                 "args": {"base_ch": args.base_ch, "n_bins": args.n_bins,
                          "num_bins": num_bins,
                          "balance_color_groups": args.balance_color_groups}},
                CKPT_DIR / f"checkpoint_epoch_{epoch:03d}.pth"
            )

    print(f"\nTreino concluido! Melhor loss: {best_loss:.6f}")
    print(f"   Modelo: {CKPT_DIR / 'best_model.pth'}")
    plot_loss_curve(train_losses, PLOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Treino GPU (Colab) V2")
    parser.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size",  type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",          type=float, default=DEFAULT_LR)
    parser.add_argument("--base_ch",     type=int,   default=DEFAULT_BASE_CH)
    parser.add_argument("--n_bins",      type=int,   default=DEFAULT_N_BINS)
    parser.add_argument("--num_workers", type=int,   default=2)
    parser.add_argument("--balance_color_groups", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Usa WeightedRandomSampler para balancear grupos de cor")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
