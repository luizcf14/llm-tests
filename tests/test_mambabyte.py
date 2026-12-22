"""Testes do pacote desacoplado src/mambabyte/."""

import json

import torch

from src.mambabyte import (
    BOS_ID,
    EOS_ID,
    ByteCodec,
    ByteJsonlDataset,
    Mamba3Block,
    MambaBlock,
    MambaByteConfig,
    MambaByteForCausalLM,
    MambaByteTrainer,
    TrainConfig,
    build_optimizer,
    list_presets,
)
from src.mambabyte.ssm import selective_scan_chunked, selective_scan_ref


def _tiny_cfg() -> MambaByteConfig:
    return MambaByteConfig(d_model=64, n_layers=2, d_state=8, d_conv=4, expand=2)


def test_byte_codec_roundtrip_ptbr_e_emoji():
    texto = "Ação, coração, São Paulo — 100% português! 🚀"
    ids = ByteCodec.encode(texto, add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert all(0 <= i < 260 for i in ids)
    assert ByteCodec.decode(ids) == texto


def test_mamba_block_estritamente_causal():
    torch.manual_seed(0)
    block = MambaBlock(_tiny_cfg()).eval()
    x1 = torch.randn(2, 12, 64)
    x2 = x1.clone()
    x2[:, 7:, :] = torch.randn_like(x2[:, 7:, :])  # altera apenas o futuro (t >= 7)

    with torch.no_grad():
        y1 = block(x1)
        y2 = block(x2)
    assert torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(y1[:, 7:, :], y2[:, 7:, :])


def test_mamba_block_step_equivale_ao_forward():
    torch.manual_seed(1)
    block = MambaBlock(_tiny_cfg()).eval()
    x = torch.randn(2, 10, 64)

    with torch.no_grad():
        y_full = block(x)
        conv_s, ssm_s = block.init_state(batch_size=2, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(x.shape[1]):
            y_t, conv_s, ssm_s = block.step(x[:, t, :], conv_s, ssm_s)
            ys.append(y_t)
        y_step = torch.stack(ys, dim=1)

    assert torch.allclose(y_full, y_step, atol=1e-5, rtol=1e-4)


def test_modelo_forward_loss_backward_e_bf16():
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    model = MambaByteForCausalLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(ids, labels=ids)

    assert logits.shape == (2, 16, cfg.vocab_size)
    assert logits.dtype == torch.float32
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"grad ausente em {name}"
        assert torch.isfinite(p.grad).all(), f"grad NaN/Inf em {name}"

    # Verifica estabilidade em bfloat16 no forward.
    model_bf16 = MambaByteForCausalLM(cfg).to(torch.bfloat16)
    logits_bf16, _ = model_bf16(ids)
    assert logits_bf16.dtype == torch.float32 and torch.isfinite(logits_bf16).all()


def test_modelo_generate_incremental():
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    model = MambaByteForCausalLM(cfg).eval()
    prompt = torch.tensor([ByteCodec.encode("Olá", add_bos=True, add_eos=False)], dtype=torch.long)
    out = model.generate(prompt, max_new_bytes=8, temperature=0.0)
    assert out.shape == (1, prompt.shape[1] + 8)
    assert torch.equal(out[:, : prompt.shape[1]], prompt)


def test_presets_carregam_corretamente():
    presets = list_presets()
    assert {"mini", "pequeno", "medio"}.issubset(presets)
    cfg = MambaByteConfig.from_preset("mini")
    assert cfg.vocab_size == 260
    assert cfg.d_inner == cfg.expand * cfg.d_model


def test_byte_jsonl_dataset(tmp_path):
    part = tmp_path / "part-00000.jsonl"
    docs = [{"text": f"Artigo número {i} em português com acentuação."} for i in range(6)]
    part.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")

    ds = ByteJsonlDataset([part], seq_len=32, val_every=5, split="train")
    batches = list(ds)
    assert len(batches) >= 2
    x, y = batches[0]
    assert x.shape == (32,) and torch.equal(x, y)


def test_selective_scan_chunked_equivale_ao_ref():
    torch.manual_seed(4)
    bsz, seq_len, d_inner, d_state = 2, 19, 16, 8  # seq_len não múltiplo do chunk_size=8
    u = torch.randn(bsz, seq_len, d_inner, requires_grad=True)
    delta = torch.nn.functional.softplus(torch.randn(bsz, seq_len, d_inner))
    A = -torch.exp(torch.randn(d_inner, d_state) * 0.1)
    B = torch.randn(bsz, seq_len, d_state)
    C = torch.randn(bsz, seq_len, d_state)
    D = torch.ones(d_inner)

    y_ref = selective_scan_ref(u, delta, A, B, C, D)
    u2 = u.detach().clone().requires_grad_(True)
    y_chk = selective_scan_chunked(u2, delta, A, B, C, D, chunk_size=8)

    assert torch.allclose(y_ref, y_chk, atol=1e-5, rtol=1e-4)
    y_ref.sum().backward()
    y_chk.sum().backward()
    assert torch.allclose(u.grad, u2.grad, atol=1e-5, rtol=1e-4)


def test_optimizer_separa_decay_e_no_decay():
    model = MambaByteForCausalLM(_tiny_cfg())
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)
    # A_log, D e normas nunca devem receber weight decay.
    assert id(model.layers[0].A_log) in no_decay_ids
    assert id(model.layers[0].D) in no_decay_ids
    assert id(model.layers[0].norm.weight) in no_decay_ids
    assert id(model.layers[0].in_proj.weight) in decay_ids


def test_trainer_overfit_e_checkpoint_resume(tmp_path):
    part = tmp_path / "part-00000.jsonl"
    docs = [{"text": "O Brasil é um país da América do Sul com língua portuguesa. " * 4}] * 4
    part.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")

    out_dir = tmp_path / "run"
    tcfg = TrainConfig(
        preset="tiny",
        data_dir=str(tmp_path),
        out_dir=str(out_dir),
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        max_steps=8,
        lr=5e-3,
        warmup_steps=2,
        log_interval=4,
        eval_interval=0,
        sample_interval=0,
        save_interval=0,
        overfit_one_batch=True,
        device="cpu",
    )
    trainer = MambaByteTrainer(_tiny_cfg(), tcfg, [part])
    res1 = trainer.train()
    assert (out_dir / "latest.pt").exists()
    assert res1["train_loss"] < 4.5  # começa em ~ln(260) ≈ 5.56

    # Retoma por mais 4 passos e confirma que continua de step=8 -> 12.
    tcfg.max_steps = 12
    tcfg.resume_from = str(out_dir / "latest.pt")
    trainer2 = MambaByteTrainer(_tiny_cfg(), tcfg, [part])
    assert trainer2.step == 8
    res2 = trainer2.train()
    assert res2["step"] == 12.0
    assert res2["train_loss"] < res1["train_loss"]


def _tiny_v3_cfg() -> MambaByteConfig:
    return MambaByteConfig(
        d_model=64, n_layers=2, ssm_version=3, d_state=8, expand=2, headdim=32, mimo_rank=2
    )


def test_mamba3_block_estritamente_causal():
    torch.manual_seed(10)
    block = Mamba3Block(_tiny_v3_cfg()).eval()
    x1 = torch.randn(2, 12, 64)
    x2 = x1.clone()
    x2[:, 7:, :] = torch.randn_like(x2[:, 7:, :])

    with torch.no_grad():
        y1 = block(x1)
        y2 = block(x2)
    assert torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-5, rtol=1e-4)
    assert not torch.allclose(y1[:, 7:, :], y2[:, 7:, :])


def test_mamba3_block_step_equivale_ao_forward():
    torch.manual_seed(11)
    block = Mamba3Block(_tiny_v3_cfg()).eval()
    # Testa com comprimento que cruza múltiplos chunks se necessário.
    block.chunk_size = 4
    x = torch.randn(2, 11, 64)

    with torch.no_grad():
        y_full = block(x)
        state = block.init_state(batch_size=2, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(x.shape[1]):
            y_t, *new_state = block.step(x[:, t, :], *state)
            state = tuple(new_state)
            ys.append(y_t)
        y_step = torch.stack(ys, dim=1)

    assert torch.allclose(y_full, y_step, atol=1e-5, rtol=1e-4)


def test_mamba3_modelo_forward_backward_bf16_e_generate():
    torch.manual_seed(12)
    cfg = _tiny_v3_cfg()
    model = MambaByteForCausalLM(cfg)
    assert isinstance(model.layers[0], Mamba3Block)

    ids = torch.randint(0, cfg.vocab_size, (2, 14))
    logits, loss = model(ids, labels=ids)
    assert logits.shape == (2, 14, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"grad ausente em {name}"
        assert torch.isfinite(p.grad).all(), f"grad NaN/Inf em {name}"

    model_bf16 = MambaByteForCausalLM(cfg).to(torch.bfloat16).eval()
    logits_bf16, _ = model_bf16(ids)
    assert logits_bf16.dtype == torch.float32 and torch.isfinite(logits_bf16).all()

    prompt = torch.tensor([ByteCodec.encode("Olá", add_bos=True, add_eos=False)], dtype=torch.long)
    out = model.eval().generate(prompt, max_new_bytes=6, temperature=0.0)
    assert out.shape == (1, prompt.shape[1] + 6)


def test_presets_v3_carregam():
    presets = list_presets()
    assert {"mini_v3", "pequeno_v3"}.issubset(presets)
    cfg = MambaByteConfig.from_preset("mini_v3")
    assert cfg.ssm_version == 3 and cfg.mimo_rank == 4


def test_byte_jsonl_dataset_shuffle(tmp_path):
    paths = []
    for p_idx in range(3):
        part = tmp_path / f"part-{p_idx:05d}.jsonl"
        docs = [{"text": f"Parte {p_idx} artigo {i} com texto único em português. " * 3} for i in range(6)]
        part.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")
        paths.append(part)

    seq_plain = [x.tolist() for x, _ in ByteJsonlDataset(paths, seq_len=32, val_every=999, split="train", shuffle=False)]
    seq_shuf = [x.tolist() for x, _ in ByteJsonlDataset(paths, seq_len=32, val_every=999, split="train", shuffle=True, shuffle_buffer=16, seed=7)]
    assert len(seq_plain) == len(seq_shuf) and len(seq_plain) >= 10
    assert seq_plain != seq_shuf



