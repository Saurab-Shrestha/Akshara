"""
SFT: chat template, assistant-only loss mask, and an end-to-end run of
scripts/pretrain.py on chat data starting from a pretrained checkpoint.

    PYTHONPATH=. pytest -q tests/test_sft.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint import load_checkpoint  # noqa: E402
from src.data.chat import ChatDataset, encode_chat, pad_collate  # noqa: E402
from src.models.hybrid_decoder import HybridDecoder  # noqa: E402

TOK = AutoTokenizer.from_pretrained(str(ROOT / "tokenizer/akshara-bpe"))
CONV = [{"role": "system", "content": "You are Akshara."},
        {"role": "user", "content": "नेपालको राजधानी कहाँ हो?"},
        {"role": "assistant", "content": "काठमाडौं।"},
        {"role": "user", "content": "Weather in Pokhara?"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "weather", "arguments": {"city": "Pokhara"}}]},
        {"role": "tool", "content": "{\"temp_c\": 21}"},
        {"role": "assistant", "content": "पोखरामा २१°C छ।"}]
TOOLS = [{"name": "weather", "parameters": {"city": "string"}}]


def test_only_assistant_tokens_are_trained():
    ids, train = encode_chat(CONV, TOK, TOOLS)
    trained = TOK.decode([t for t, k in zip(ids, train) if k])
    assert trained == ("काठमाडौं।<|im_end|>"
                       '<tool_call>{"name": "weather", "arguments": {"city": "Pokhara"}}</tool_call><|im_end|>'
                       "पोखरामा २१°C छ।<|im_end|>")
    full = TOK.decode(ids)
    assert full.startswith("<|bos|><|im_start|>system\nYou are Akshara.\n\nYou can call these tools.")
    assert "<|im_start|>tool\n{\"temp_c\": 21}<|im_end|>" in full


def test_generation_prompt_matches_training_prefix():
    """Inference must build exactly the tokens the model was trained to answer after."""
    prompt, _ = encode_chat(CONV[:2], TOK, add_generation_prompt=True)
    trained, mask = encode_chat(CONV[:3], TOK)
    assert trained[: len(prompt)] == prompt and mask.index(True) == len(prompt)


def test_dataset_shift_truncation_and_padding(tmp_path):
    p = tmp_path / "sft.jsonl"
    p.write_text("\n".join(json.dumps({"messages": m}) for m in [CONV[:3], CONV]))
    ds = ChatDataset(str(p), TOK, max_seq_len=1000)
    x, y = ds[0]
    ids, train = encode_chat(CONV[:3], TOK)
    assert x.tolist() == ids[:-1] and (y != -100).sum() == sum(train)
    assert TOK.decode(y[y != -100]) == "काठमाडौं।<|im_end|>"
    xs, ys = pad_collate([ds[0], ds[1]])
    assert xs.shape == ys.shape == (2, len(ds[1][0])) and (ys[0, len(x):] == -100).all()
    short = ChatDataset(str(p), TOK, max_seq_len=8)                # cut off before any answer
    assert len(short[0][0]) == 8 and (short[0][1] == -100).all()


def test_sft_end_to_end_from_pretrained(tmp_path):
    tiny = dict(vocab_size=49152, n_embed=64, n_heads=2, n_kv_heads=1, n_layers=4,
                max_seq_len=64, attn_every=4, use_fla=False, qk_norm=True, gdn_impl="native")
    torch.manual_seed(0)
    init = tmp_path / "pretrained.pt"
    torch.save({"model_state_dict": HybridDecoder(**tiny).state_dict(), "step": 0}, init)
    rows = [[{"role": "user", "content": f"{a} + {b}?"}, {"role": "assistant", "content": str(a + b)}]
            for a in range(4) for b in range(4)]
    for name in ("train.jsonl", "val.jsonl"):
        (tmp_path / name).write_text("\n".join(json.dumps({"messages": r}) for r in rows))
    ckpt = tmp_path / "sft.pt"
    cfg = dict(tiny, device="cpu", tokenizer=str(ROOT / "tokenizer/akshara-bpe"), data_format="chat",
               train_path=str(tmp_path / "train.jsonl"), dev_path=str(tmp_path / "val.jsonl"),
               init_ckpt=str(init), batch_size=4, grad_accum=1, train_steps=41, warmup_steps=2,
               schedule="cosine", optimizer="muon", lr=3e-3, min_lr=3e-4, eval_steps=20, eval_iters=2,
               save_every=100, use_amp=False, use_gradient_checkpointing=False, compile=False,
               ce_chunk=0, out_ckpt=str(ckpt), log_dir=str(tmp_path / "logs"), hf_repo=None)
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, "scripts/pretrain.py", "--config", str(tmp_path / "cfg.json")],
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "initialised weights from" in r.stdout and "[eval]" in r.stdout
    losses = [float(v) for v in re.findall(r"step +\d+ \| loss ([\d.]+)", r.stdout)]
    assert len(losses) == 3 and losses[-1] < losses[0] / 2, losses
    assert load_checkpoint(ckpt)["step"] == 41


def test_prepare_sft_helpers():
    from scripts import prepare_sft as ps
    assert all(hasattr(ps, "load_" + loader.partition(":")[0]) for loader, *_ in ps.SOURCES.values())
    assert ps.chat("q", "a") == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert ps.valid(ps.chat("q", "a")) and not ps.valid(ps.chat("q", " "))
    assert not ps.valid([{"role": "user", "content": "q"}])                     # no answer
    assert not ps.valid(ps.chat("q", "a" * (ps.MAX_CHARS + 1)))
