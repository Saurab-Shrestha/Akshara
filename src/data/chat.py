"""
Chat data for supervised fine-tuning (SFT).

FORMAT (ChatML, the special tokens are already in the 48k tokenizer):

    <|bos|><|im_start|>system
    You are Akshara.<|im_end|>
    <|im_start|>user
    नेपालको राजधानी कहाँ हो?<|im_end|>
    <|im_start|>assistant
    काठमाडौं।<|im_end|>

Only the assistant's text and its closing <|im_end|> are trained on (the
targets of every other position are -100). The model learns to answer, not to
imitate users, and <|im_end|> teaches it when to stop: generation stops on it.

JSONL rows:
    {"messages": [{"role": "system" | "user" | "assistant" | "tool", "content": "..."}],
     "tools": [...]}                                    # optional, JSON schemas

Tool use (Hermes/Qwen style, plain text, no extra special tokens): the tool
schemas go into the system turn, an assistant message may carry
"tool_calls": [{"name": ..., "arguments": {...}}] rendered as
<tool_call>{json}</tool_call>, and tool results come back as role "tool".

encode_chat() is the single source of truth: training and inference
(add_generation_prompt=True) build the same token sequence.
"""

from __future__ import annotations

import json

import torch
from torch.utils.data import Dataset

TOOLS_HEADER = "You can call these tools. To call one, reply with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>.\n"


def _render(msg: dict) -> str:
    text = msg.get("content") or ""
    for call in msg.get("tool_calls") or []:
        call = call.get("function", call)                        # OpenAI {"function": {...}} or flat
        args = call.get("arguments", {})
        args = json.loads(args) if isinstance(args, str) else args
        text += ("\n" if text else "") + "<tool_call>" + json.dumps(
            {"name": call["name"], "arguments": args}, ensure_ascii=False) + "</tool_call>"
    return text


def encode_chat(messages: list[dict], tok, tools: list | None = None,
                add_generation_prompt: bool = False) -> tuple[list[int], list[bool]]:
    """Token ids of a conversation, and per token whether it is trained on."""
    start, end = tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    nl = tok.encode("\n", add_special_tokens=False)
    if tools:
        spec = TOOLS_HEADER + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        if messages and messages[0]["role"] == "system":
            messages = [{**messages[0], "content": messages[0]["content"] + "\n\n" + spec}] + messages[1:]
        else:
            messages = [{"role": "system", "content": spec}] + messages

    ids, train = [tok.bos_token_id], [False]
    for m in messages:
        head = [start] + tok.encode(m["role"] + "\n", add_special_tokens=False)
        body = tok.encode(_render(m), add_special_tokens=False) + [end]
        learn = m["role"] == "assistant" and m.get("train", True)
        ids += head + body + nl
        train += [False] * len(head) + [learn] * len(body) + [False] * len(nl)
    if add_generation_prompt:
        head = [start] + tok.encode("assistant\n", add_special_tokens=False)
        ids += head
        train += [False] * len(head)
    return ids, train


class ChatDataset(Dataset):
    """SFT rows → (input_ids, targets) of up to max_seq_len, targets -100 off the assistant."""

    def __init__(self, path: str, tok, max_seq_len: int):
        self.tok, self.L = tok, max_seq_len
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        ids, train = encode_chat(r["messages"], self.tok, r.get("tools"))
        ids, train = ids[: self.L + 1], train[: self.L + 1]      # truncation drops the tail
        x = torch.tensor(ids[:-1])
        y = torch.tensor([t if keep else -100 for t, keep in zip(ids[1:], train[1:])])
        return x, y


def pad_collate(batch, pad_id: int = 0):
    """Right-pad to the longest row in the batch (causal model: padding sits after
    every real token, so it changes nothing; its targets are -100)."""
    n = max(len(x) for x, _ in batch)
    xs = torch.full((len(batch), n), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xs[i, : len(x)], ys[i, : len(y)] = x, y
    return xs, ys
