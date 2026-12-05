"""
Build the SFT mix: Nepali + English chat, translation, JSON / tool calls, refusals.

    PYTHONPATH=. python scripts/prepare_sft.py --out_dir data/sft
    PYTHONPATH=. python scripts/prepare_sft.py --out_dir /tmp/sft_small --scale 0.01   # quick look

Every source is converted to the chat format of src/data/chat.py:
    {"messages": [{"role", "content"}], "source": ..., "lang": ...}
then deduplicated, shuffled and split 99/1 into train.jsonl / val.jsonl.

SOURCES (row caps at --scale 1; license in brackets)
  English / general
    smoltalk          HuggingFaceTB/smoltalk "all": SmolLM2's SFT mix. Chat, math,
                      rewriting, summarizing, constraint following, APIGen
                      function calls                                 [Apache-2.0]
    hermes            NousResearch/hermes-function-calling-v1: tool calls and
                      JSON-mode answers (schema in the system turn)  [Apache-2.0]
    coconot           allenai/coconot "original": refuse unsafe / unanswerable
                      requests. Its "contrast" test set (safe look-alikes)
                      stays held out to measure over-refusal          [ODC-BY]
  Nepali
    aya-npi           CohereLabs/aya_dataset, Nepali rows: written by native
                      speakers, so repeated 2×                       [Apache-2.0]
    indicalign-*      ai4bharat/indic-align, npi_Deva column: Dolly, WikiHow,
                      OASST, ShareLlama, Wiki-Conv/Chat (Anudesh
                      has no per-language column), and the
                      HH-RLHF / Toxic-Matrix refusals, translated     [CC-BY-4.0]
    aya-collection    CohereLabs/aya_collection_language_split "nepali":
                      templated tasks (QA, summarizing, ...), translated; capped
                      per source dataset so no single template dominates [Apache-2.0]
    alpaca-npi        Saugatkafley/alpaca-nepali-sft: Alpaca translated to Nepali.
                      Alpaca is CC BY-NC and GPT-generated: train-only    [train-only]
    bpcc-translate    ai4bharat/BPCC human-translated en↔ne pairs as translation
                      requests, instructions in English and Nepali    [CC-BY-4.0]

Rows from train-only sources carry "train_only": true and must never be
redistributed (docs/DATASHEET.md §5).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path

MAX_CHARS = 12_000          # longer conversations would mostly be cut at 2048 tokens

# name: (loader, cap at scale 1, lang, train_only)
SOURCES = {
    "smoltalk":               ("smoltalk", 120_000, "eng", False),
    "hermes":                 ("hermes", 12_000, "eng", False),
    "coconot":                ("coconot", 15_000, "eng", False),
    "aya-npi":                ("aya_npi", 8_000, "npi", False),
    "indicalign-dolly":       ("indicalign:indicalign-instruct/dolly/Dolly.parquet", 15_000, "npi", False),
    "indicalign-wikihow":     ("indicalign:indicalign-instruct/wikihow/wiki_how.parquet", 20_000, "npi", False),
    "indicalign-oasst":       ("indicalign:indicalign-instruct/oasst/oasst.parquet", 20_000, "npi", False),
    "indicalign-sharellama":  ("indicalign:indicalign-instruct/indicsharellama/indic_sharellama.parquet", 20_000, "npi", False),
    "indicalign-wikiconv":    ("indicalign:indicalign-instruct/wiki_conv/wiki_conv.parquet", 10_000, "npi", False),
    "indicalign-wikichat":    ("indicalign:indicalign-instruct/wiki_chat/wiki_chat_0000_of_0031.parquet", 10_000, "npi", False),
    "indicalign-hhrlhf":      ("indicalign:indicalign-toxic/hhrlhf/hh-rlhf.parquet", 5_000, "npi", False),
    "indicalign-toxicmatrix": ("indicalign:indicalign-toxic/toxicmatrix/toxic_prompts_sarvam.parquet", 5_000, "npi", False),
    "aya-collection":         ("aya_collection", 60_000, "npi", False),
    "alpaca-npi":             ("alpaca_npi", 52_000, "npi", True),
    "bpcc-translate":         ("bpcc", 20_000, "eng-npi", False),
}

TRANSLATE = [  # (instruction template, from, to); {text} is the source sentence
    ("Translate to Nepali:\n{text}", "eng", "npi"),
    ("Translate this into English:\n{text}", "npi", "eng"),
    ("निम्न वाक्यलाई नेपालीमा अनुवाद गर्नुहोस्:\n{text}", "eng", "npi"),
    ("यसलाई अङ्ग्रेजीमा अनुवाद गर्नुहोस्:\n{text}", "npi", "eng"),
    ("What is this in Nepali? \"{text}\"", "eng", "npi"),
]


def chat(*turns: str) -> list[dict]:
    """chat(user, assistant, user, assistant, ...) → messages. A trailing
    unanswered user turn is dropped: it would teach nothing."""
    turns = turns[: len(turns) // 2 * 2]
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": (t or "").strip()}
            for i, t in enumerate(turns)]


# ── loaders: each yields messages lists ───────────────────────────────────────

def load_smoltalk(cap):
    from datasets import load_dataset
    for r in load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True).shuffle(seed=0, buffer_size=50_000):
        yield r["messages"]


def load_hermes(cap):
    """Hermes uses ShareGPT turns; its <tool_call> / <tool_response> tags are
    the same plain-text convention as src/data/chat.py, so values pass through."""
    from datasets import load_dataset
    roles = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    for config in ("func_calling_singleturn", "func_calling", "glaive_func_calling",
                   "json_mode_singleturn", "json_mode_agentic"):
        for r in load_dataset("NousResearch/hermes-function-calling-v1", config, split="train"):
            yield [{"role": roles[t["from"]], "content": t["value"]} for t in r["conversations"]]


def load_coconot(cap):
    from datasets import load_dataset
    # "contrast" (safe look-alikes) ships only as a test split: keep it for
    # measuring over-refusal, never train on it.
    for r in load_dataset("allenai/coconot", "original", split="train"):
        yield chat(r["prompt"], r["response"])


def load_aya_npi(cap):
    from datasets import load_dataset
    rows = [r for r in load_dataset("CohereLabs/aya_dataset", split="train") if r["language_code"] == "npi"]
    for r in rows * 2:                                    # human-written: worth a second epoch
        yield chat(r["inputs"], r["targets"])


def load_indicalign(cap, path):
    """npi_Deva holds a Python-literal list of [user, assistant] turn pairs."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    table = pq.read_table(hf_hub_download("ai4bharat/indic-align", path, repo_type="dataset"),
                          columns=["npi_Deva"])
    for cell in table.column("npi_Deva").to_pylist():
        try:
            pairs = ast.literal_eval(cell) if isinstance(cell, str) else cell
            yield chat(*itertools.chain.from_iterable(pairs))
        except (ValueError, SyntaxError, TypeError):
            continue


def load_aya_collection(cap):
    """Rows are grouped by source dataset: read all three shards and cap each
    dataset at an equal share, so one translated template can't take over."""
    from datasets import load_dataset
    ds = load_dataset("parquet", split="train", streaming=True, columns=["inputs", "targets", "dataset_name"],
                      data_files="hf://datasets/CohereLabs/aya_collection_language_split/nepali/train-*.parquet")
    per, seen = max(1, cap // 30), Counter()
    for r in ds:
        if seen[r["dataset_name"]] < per:
            seen[r["dataset_name"]] += 1
            yield chat(r["inputs"], r["targets"])


def load_alpaca_npi(cap):
    from datasets import load_dataset
    for r in load_dataset("Saugatkafley/alpaca-nepali-sft", split="train"):
        prompt = (r.get("instruction") or "") + (f"\n\n{r['input']}" if r.get("input") else "")
        yield chat(prompt, r.get("output"))                     # empty fields are dropped by valid()


def load_bpcc(cap):
    from huggingface_hub import hf_hub_download
    rng = random.Random(0)
    path = hf_hub_download("ai4bharat/BPCC", "bpcc-seed-latest/npi_Deva.tsv", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        si, ti = head.index("src"), head.index("tgt")
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= max(si, ti) or not cols[si].strip() or not cols[ti].strip():
                continue
            unq = lambda t: t[1:-1].replace('""', '"') if len(t) > 1 and t[0] == t[-1] == '"' else t
            text = {"eng": unq(cols[si].strip()), "npi": unq(cols[ti].strip())}
            if text["npi"].count('"') % 2 or text["eng"].count('"') % 2:   # broken CSV quoting
                continue
            template, src, tgt = rng.choice(TRANSLATE)
            yield chat(template.format(text=text[src]), text[tgt])


def take(name: str, scale: float):
    loader, cap, lang, train_only = SOURCES[name]
    cap = max(1, int(cap * scale))
    fn, _, arg = loader.partition(":")
    gen = globals()[f"load_{fn}"](cap, arg) if arg else globals()[f"load_{fn}"](cap)
    n = 0
    for messages in gen:
        if not valid(messages):
            continue
        row = {"messages": messages, "source": name, "lang": lang}
        if train_only:
            row["train_only"] = True
        yield row
        n += 1
        if n >= cap:
            return


def valid(messages: list[dict]) -> bool:
    """At least one non-empty assistant turn, nothing empty elsewhere, not too long."""
    return (any(m["role"] == "assistant" and m["content"].strip() for m in messages)
            and all(isinstance(m.get("content"), str) and m["content"].strip() for m in messages)
            and sum(len(m["content"]) for m in messages) <= MAX_CHARS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/sft")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every row cap (0.01 = quick test)")
    ap.add_argument("--only", default=None, help="comma-separated source names")
    args = ap.parse_args()
    names = args.only.split(",") if args.only else list(SOURCES)

    rows, seen, counts = [], set(), defaultdict(int)
    for name in names:
        before = len(rows)
        for attempt in range(1, 4):                            # HF downloads drop connections
            new, keys = [], set()
            try:
                for row in take(name, args.scale):
                    key = hashlib.blake2b(json.dumps(row["messages"], ensure_ascii=False).encode(),
                                          digest_size=12).digest()
                    if (key in seen or key in keys) and name != "aya-npi":   # aya-npi repeats on purpose
                        continue
                    keys.add(key)
                    new.append(row)
                rows += new
                seen |= keys
                break
            except Exception as e:                             # one broken source must not sink the build
                print(f"[sft] {name}: attempt {attempt} failed, {type(e).__name__}: {str(e)[:200]}")
        counts[name] = len(rows) - before
        print(f"[sft] {name:<24} {counts[name]:>8,} rows")

    random.Random(0).shuffle(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_val = 0
    with open(out / "train.jsonl", "w", encoding="utf-8") as tr, open(out / "val.jsonl", "w", encoding="utf-8") as va:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            is_val = zlib.crc32(line.encode()) % 100 == 0 and row["source"] != "aya-npi"   # aya-npi repeats
            (va if is_val else tr).write(line)
            n_val += is_val
    by_lang = Counter(r["lang"] for r in rows)
    print(f"[sft] {len(rows):,} conversations ({n_val:,} val) → {out}/train.jsonl, val.jsonl")
    print("[sft] by language: " + ", ".join(f"{k} {v / len(rows):.0%}" for k, v in by_lang.most_common()))


if __name__ == "__main__":
    main()
