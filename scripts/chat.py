"""
Talk to an SFT checkpoint in the terminal.

    PYTHONPATH=. python scripts/chat.py --ckpt checkpoints/sft_v2.pt --device cuda
    PYTHONPATH=. python scripts/chat.py --ckpt checkpoints/sft_v2.pt --system "Reply in Nepali."

Prompts are built with src/data/chat.py:encode_chat, the same function SFT
trained on, and generation stops at <|im_end|>. Empty line or Ctrl-D quits,
"/reset" starts a new conversation.
"""

import argparse

import torch

from scripts.lm_sample import load
from src.data.chat import encode_chat


def reply(model, tok, messages, device, max_seq_len, max_new=512, temperature=0.7, top_p=0.9):
    ids, _ = encode_chat(messages, tok, add_generation_prompt=True)
    ids = ids[-(max_seq_len - 1):]                              # ponytail: oldest turns fall off
    end = tok.convert_tokens_to_ids("<|im_end|>")
    x = torch.tensor([ids], device=device)
    out = model.generate(x, min(max_new, max_seq_len - len(ids)), temperature=temperature,
                         top_p=top_p, eos_token_id=end)[0, len(ids):].tolist()
    return tok.decode(out[: out.index(end)] if end in out else out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_new", type=int, default=512)
    a = ap.parse_args()

    model, tok, max_seq_len, step = load(a.ckpt, a.device)
    print(f"[chat] {a.ckpt} (step {step}). Empty line quits, /reset clears.\n")
    start = [{"role": "system", "content": a.system}] if a.system else []
    messages = list(start)
    while True:
        try:
            user = input("you> ").strip()
        except EOFError:
            break
        if not user:
            break
        if user == "/reset":
            messages = list(start)
            continue
        messages.append({"role": "user", "content": user})
        answer = reply(model, tok, messages, a.device, max_seq_len, a.max_new, a.temperature)
        messages.append({"role": "assistant", "content": answer})
        print(f"akshara> {answer}\n")


if __name__ == "__main__":
    main()
