"""Codec UTF-8 e dataset de bytes para MambaByte (sem tokenizer externo).

Lê diretamente arquivos JSONL limpos (ex.: data/clean/parts/*.jsonl) com o campo
`text`, convertendo cada documento para sequência de bytes [BOS, ...utf8..., EOS].
"""

import json
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import IterableDataset

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
UNK_ID = 259


class ByteCodec:
    """Conversor determinístico texto UTF-8 <-> lista de IDs [0..259]."""

    vocab_size: int = 260

    @staticmethod
    def encode(text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids = [BOS_ID, *ids]
        if add_eos:
            ids.append(EOS_ID)
        return ids

    @staticmethod
    def decode(ids: list[int], skip_special: bool = True) -> str:
        raw = bytes(i for i in ids if 0 <= i <= 255) if skip_special else bytes(
            i & 0xFF for i in ids
        )
        return raw.decode("utf-8", errors="replace")


class ByteJsonlDataset(IterableDataset):
    """Stream de blocos fixos de bytes a partir de JSONLs limpos (campo `text`)."""

    def __init__(
        self,
        paths: list[Path | str],
        seq_len: int = 1024,
        val_every: int = 500,
        split: str = "train",
        shuffle: bool = False,
        shuffle_buffer: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError("split deve ser 'train' ou 'val'")
        self.paths = [Path(p) for p in paths]
        self.seq_len = seq_len
        self.val_every = val_every
        self.split = split
        self.shuffle = shuffle
        self.shuffle_buffer = max(1, int(shuffle_buffer))
        self.seed = seed
        self._epoch = 0

    def _iter_chunks(self, paths: list[Path]) -> Iterator[torch.Tensor]:
        buf: list[int] = []
        doc_i = 0
        for path in paths:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    is_val = doc_i % self.val_every == 0
                    doc_i += 1
                    if (self.split == "val") != is_val:
                        continue
                    rec = json.loads(line)
                    text = rec.get("text") or ""
                    if not text:
                        continue
                    buf.extend(ByteCodec.encode(text, add_bos=True, add_eos=True))
                    while len(buf) >= self.seq_len:
                        chunk = torch.tensor(buf[: self.seq_len], dtype=torch.long)
                        del buf[: self.seq_len]
                        yield chunk

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        paths = list(self.paths)
        if not self.shuffle:
            for chunk in self._iter_chunks(paths):
                yield chunk, chunk.clone()
            return

        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        rng.shuffle(paths)

        # Reservoir/buffer shuffle: mistura blocos de diferentes artigos sem carregar tudo em RAM.
        reservoir: list[torch.Tensor] = []
        for chunk in self._iter_chunks(paths):
            if len(reservoir) < self.shuffle_buffer:
                reservoir.append(chunk)
            else:
                idx = rng.randrange(len(reservoir))
                out = reservoir[idx]
                reservoir[idx] = chunk
                yield out, out.clone()

        rng.shuffle(reservoir)
        for out in reservoir:
            yield out, out.clone()
