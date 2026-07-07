"""
dataset.py
==========
Define o PokemonDataset -- um torch.utils.data.Dataset que carrega os canais
L e AB pre-processados dos Pokemons.

Cada amostra retornada eh um dicionario:
    {
        "L"       : FloatTensor de shape (1, H, W)  -- entrada da rede
        "AB"      : FloatTensor de shape (2, H, W)  -- canais AB continuos
        "AB_bins" : LongTensor  de shape (H, W)     -- indice do bin (alvo classificacao)
        "id"      : int                              -- numero do Pokemon
    }
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from color_bins import ab_to_bin_index, N_BINS, IGNORE_INDEX
from color_groups import compute_color_group_from_arrays, load_color_group_manifest


class PokemonDataset(Dataset):
    """
    Dataset de canais LAB de Pokemons pre-processados.

    Parametros
    ----------
    data_dir : str ou Path
        Diretorio base (ex: 'data/train' ou 'data/test').
    augment : bool
        Se True, aplica flip horizontal aleatorio (apenas no treino).
    n_bins : int
        Numero de divisoes por eixo para quantizacao AB.
    """

    def __init__(self, data_dir: str | Path, augment: bool = False, n_bins: int = N_BINS):
        self.data_dir = Path(data_dir)
        self.augment  = augment
        self.n_bins   = n_bins

        self.l_dir  = self.data_dir / "L"
        self.ab_dir = self.data_dir / "AB"
        self.mask_dir = self.data_dir / "mask"
        self.color_group_records = load_color_group_manifest(self.data_dir)

        # Lista os IDs disponiveis (baseado nos arquivos .npy do canal L)
        l_files = sorted(self.l_dir.glob("*.npy"), key=lambda p: int(p.stem))
        self.ids = [int(p.stem) for p in l_files]

        if len(self.ids) == 0:
            raise RuntimeError(
                f"Nenhum arquivo .npy encontrado em '{self.l_dir}'.\n"
                "Execute 'python src/preprocess.py' primeiro."
            )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        pokemon_id = self.ids[index]

        # Carrega canais
        L  = np.load(self.l_dir  / f"{pokemon_id}.npy")   # (H, W)    float32
        AB = np.load(self.ab_dir / f"{pokemon_id}.npy")   # (2, H, W) float32
        mask_path = self.mask_dir / f"{pokemon_id}.npy"
        if mask_path.exists():
            mask = np.load(mask_path).astype(bool)
        else:
            mask = np.ones_like(L, dtype=bool)

        color_info = self.color_group_records.get(pokemon_id)
        if color_info is None:
            color_info = compute_color_group_from_arrays(AB, mask)

        # Augmentacao: flip horizontal aleatorio (apenas no treino)
        if self.augment and torch.rand(1).item() > 0.5:
            L  = np.fliplr(L).copy()
            AB = np.flip(AB, axis=2).copy()
            mask = np.fliplr(mask).copy()

        # Quantizar AB em indices de bin
        AB_bins = ab_to_bin_index(AB, self.n_bins)   # (H, W) int64
        AB_bins = AB_bins.copy()
        AB_bins[~mask] = IGNORE_INDEX

        # Tensores
        L_tensor      = torch.from_numpy(L).unsqueeze(0)          # (1, H, W)
        AB_tensor     = torch.from_numpy(AB)                      # (2, H, W)
        AB_bins_tensor = torch.from_numpy(AB_bins)                # (H, W) long
        mask_tensor    = torch.from_numpy(mask)                   # (H, W) bool

        return {
            "L"       : L_tensor,
            "AB"      : AB_tensor,
            "AB_bins" : AB_bins_tensor,
            "mask"    : mask_tensor,
            "color_group"     : color_info["color_group"],
            "color_group_id"  : color_info["color_group_id"],
            "mean_a"          : color_info["mean_a"],
            "mean_b"          : color_info["mean_b"],
            "foreground_ratio": color_info["foreground_ratio"],
            "id"      : pokemon_id,
        }

    def get_color_group_ids(self) -> list[int]:
        """Retorna os IDs dos grupos de cor na mesma ordem de self.ids."""
        group_ids = []
        for pokemon_id in self.ids:
            color_info = self.color_group_records.get(pokemon_id)
            if color_info is None:
                AB = np.load(self.ab_dir / f"{pokemon_id}.npy")
                mask_path = self.mask_dir / f"{pokemon_id}.npy"
                if mask_path.exists():
                    mask = np.load(mask_path).astype(bool)
                else:
                    mask = np.ones(AB.shape[1:], dtype=bool)
                color_info = compute_color_group_from_arrays(AB, mask)
            group_ids.append(int(color_info["color_group_id"]))
        return group_ids

    def get_color_group_sample_weights(self) -> torch.DoubleTensor:
        """Retorna pesos inversos a frequencia do grupo de cada amostra."""
        group_ids = self.get_color_group_ids()
        counts = {group_id: group_ids.count(group_id) for group_id in set(group_ids)}
        weights = [1.0 / counts[group_id] for group_id in group_ids]
        return torch.DoubleTensor(weights)


# =============================================================================
# Teste rapido (executar este arquivo diretamente)
# =============================================================================
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    print("--- Verificando dataset de TREINO ---")
    train_ds = PokemonDataset(PROJECT_ROOT / "data" / "train", augment=True)
    print(f"  Total de amostras: {len(train_ds)}")

    sample = train_ds[0]
    print(f"  ID:        {sample['id']}")
    print(f"  L  shape:  {sample['L'].shape},  dtype: {sample['L'].dtype}")
    print(f"  AB shape:  {sample['AB'].shape}, dtype: {sample['AB'].dtype}")
    print(f"  AB_bins shape: {sample['AB_bins'].shape}, dtype: {sample['AB_bins'].dtype}")
    print(f"  mask shape: {sample['mask'].shape}, dtype: {sample['mask'].dtype}")
    print(f"  color_group: {sample['color_group']} ({sample['color_group_id']})")
    print(f"  mean AB: ({sample['mean_a']:.4f}, {sample['mean_b']:.4f})")
    print(f"  L  range:  [{sample['L'].min():.3f}, {sample['L'].max():.3f}]")
    print(f"  AB range:  [{sample['AB'].min():.3f}, {sample['AB'].max():.3f}]")
    valid_bins = sample["AB_bins"][sample["AB_bins"] != IGNORE_INDEX]
    print(f"  AB_bins range: [{valid_bins.min()}, {valid_bins.max()}]")
    print(f"  Foreground: {sample['mask'].float().mean() * 100:.1f}%")

    loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    batch = next(iter(loader))
    print(f"\n  Batch L       shape: {batch['L'].shape}")
    print(f"  Batch AB      shape: {batch['AB'].shape}")
    print(f"  Batch AB_bins shape: {batch['AB_bins'].shape}")
    print(f"  Batch mask    shape: {batch['mask'].shape}")
    print(f"  Batch color_group_id shape: {batch['color_group_id'].shape}")

    print("\n--- Verificando dataset de TESTE ---")
    test_ds = PokemonDataset(PROJECT_ROOT / "data" / "test", augment=False)
    print(f"  Total de amostras: {len(test_ds)}")
    print("\nOK! Dataset funcionando corretamente!")
