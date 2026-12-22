"""Dataset memory-mapped sobre os streams .bin tokenizados (uint32).

Formato produzido por scripts/build_dataset.py --stage tokenize: sequência
contínua de tokens com documentos separados por <bos>...<eos>. Janelas fixas
não sobrepostas de `seq_len+1` tokens; o último vira rótulo (next-token
prediction), estilo nanoGPT.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenBinDataset(Dataset):
    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.mm = np.memmap(str(bin_path), dtype=np.uint32, mode="r")
        if len(self.mm) <= seq_len + 1:
            raise ValueError(
                f"{bin_path}: stream com {len(self.mm)} tokens < janela {seq_len}+1"
            )
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return max(0, (len(self.mm) - 1) // self.seq_len)

    def __getitem__(self, idx: int):
        s = idx * self.seq_len
        chunk = self.mm[s : s + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y