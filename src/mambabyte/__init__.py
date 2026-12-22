"""Pacote MambaByte desacoplado do GEMA-PT (token-free, Selective SSM em bytes)."""

from src.mambabyte.config import MambaByteConfig, list_presets
from src.mambabyte.dataset import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteCodec, ByteJsonlDataset
from src.mambabyte.model import MambaByteForCausalLM
from src.mambabyte.ssm import MambaBlock, RMSNorm
from src.mambabyte.ssm3 import Mamba3Block
from src.mambabyte.trainer import MambaByteTrainer, TrainConfig, build_optimizer, cosine_lr

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "UNK_ID",
    "ByteCodec",
    "ByteJsonlDataset",
    "Mamba3Block",
    "MambaBlock",
    "MambaByteConfig",
    "MambaByteForCausalLM",
    "MambaByteTrainer",
    "RMSNorm",
    "TrainConfig",
    "build_optimizer",
    "cosine_lr",
    "list_presets",
]
