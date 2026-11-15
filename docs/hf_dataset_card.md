---
pretty_name: Akshara Corpus
configs:
  - config_name: default
    data_files:
      - split: validation
        path: val.jsonl
license: other
license_name: mixed-per-source
license_details: "Mixed: ODC-By 1.0 (FineWeb family), CC BY-SA 4.0 (Wikipedia), permissive per-file (code), CC0/CC-BY-4.0 (BPCC), and train-only sources (non-commercial, no-derivatives or all rights reserved). Private: not for redistribution."
language:
  - ne
  - en
  - hi
  - mr
  - sa
  - mai
  - new
  - bho
  - awa
  - sat
  - taj
  - lif
  - suz
  - thl
  - dty
  - xsr
  - thr
  - mgp
multilinguality: multilingual
task_categories:
  - text-generation
task_ids:
  - language-modeling
size_categories:
  - 1B<n<10B
tags:
  - nepali
  - devanagari
  - low-resource
  - languages-of-nepal
  - pretraining
  - tokenized
---

# Akshara Corpus

The pretraining corpus for **Akshara**, a small multimodal language model
built from scratch for Nepali, English and the languages of Nepal. It is
shipped pre-tokenized with Akshara's own 48k byte-level BPE tokenizer
(included), so a GPU box can download it and start training immediately.

> **Private.** Some subsets come from sources whose licenses forbid
> redistribution (see [Licenses](#licenses)). Do not make this repo public
> or share the files. A public release would ship only the redistributable
> subsets, rebuilt from the scripts.

## Versions

Each corpus version is a git tag of this repo. `main` holds the latest.

| Tag | Date | Train tokens | Notes |
|---|---|---|---|
| `v6` | 2026-11-13 | 7,118,465,920 | 28.72B chars, 9.81M docs. Exact + MinHash near-dedup of Nepali, repeated n-gram filter |

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("RanjanaLabs/akshara-corpus", "train.bin", repo_type="dataset", revision="v6")
```

## Files

| File | What |
|---|---|
| `train.bin` | 7,118,465,920 tokens, flat `uint16` (14.2 GB) |
| `val.bin` | 35,566,980 tokens, flat `uint16` |
| `val.jsonl` | The validation documents as text: `{"text": ..., "lang": "<ISO 639-3>"}` |
| `tokenizer/` | 48k byte-level BPE (`tokenizer.json`, `tokenizer_config.json`) |

The WSD decay set (1,113,317,653 tokens of FineWeb-2 ne, FineWeb-Edu, FineMath, code, Cosmopedia, Wikipedia and BPCC) lives in the companion repo `RanjanaLabs/akshara-corpus-anneal` with the same layout.

Every document is packed as `<|bos|> … <|eos|>` and documents are
concatenated. Read with:

```python
import numpy as np
tokens = np.memmap("train.bin", dtype=np.uint16, mode="r")
```

The validation split is 1 in 200 documents by CRC32 of the text, so it spans
every source.

## Composition (v6, by characters)

| Source | Share | License |
|---|---|---|
| FineWeb-Edu (EduScore ≥ 3), English | 25.1% | ODC-By 1.0 |
| FineWeb-2 Nepali (`npi_Deva`) | 18.8% | ODC-By 1.0 |
| FineWeb-2 Hindi / Marathi / Sanskrit | 13.6% / 3.1% / 0.5% | ODC-By 1.0 |
| Nepali extras: IndicCorpV2, HPLT 2.0, FinePDFs, GlotCC, DCAD | 9.6% | per source |
| Code (codeparrot-clean Python, permissive files only) | 9.4% | per-file permissive |
| The Stack dedup: JSON / YAML / Markdown | 1.0% | per-file permissive |
| FineMath 4+ | 6.3% | ODC-By 1.0 |
| Cosmopedia v2 | 4.2% | ODC-By 1.0 |
| Wikipedia en / hi / ne | 2.1% / 0.9% / 0.1% | CC BY-SA 4.0 |
| Parallel en↔ne/mai/sat: BPCC (human + mined), OPUS-100 | 1.3% | CC0 / CC-BY-4.0 / unknown (train-only) |
| Languages of Nepal (Maithili, Newari, Bhojpuri, Awadhi, Santali, Tamang, Limbu, Sunwar, Tharu, Doteli, Sherpa, Magar, …) | ~1.5% | per source |

Languages of Nepal with little text are taken whole and repeated up to 4×
(Bible-derived text 1×). Maithili, Newari and Bhojpuri (≥ 100M chars each)
are taken once.

## Processing

1. Streaming download; documents under 50 characters dropped.
2. Script filter for minority languages (≥ 50% of letters in the expected
   script: Devanagari, Limbu or Ol Chiki).
3. Exact dedup: Nepali extras (HPLT, GlotCC, …) against FineWeb-2 Nepali
   (152,364 HPLT docs removed), and across minority sources.
4. Near-dedup: MinHash LSH over word 5-grams (112 permutations, 14 bands × 8,
   Jaccard ≈ 0.75) on Nepali: 157,470 documents (4.1%) dropped.
5. Repeated n-gram filter at packing (Gopher-style, 1–13 token n-grams):
   1,945 documents dropped.
6. Tokenized with the included tokenizer.

## Tokenizer

48k (49,152) byte-level BPE with NFC normalization and a pre-tokenizer that
keeps Devanagari vowel signs and virama inside the word. Special tokens:
`<|bos|>`, `<|eos|>`, `<|pad|>`, `<|image|>`, `<|im_start|>`, `<|im_end|>`,
`<|reserved_0..9|>`.

Characters per token on held-out text (higher is better):

| | Akshara 48k | Qwen3.5 (248k) |
|---|---|---|
| Nepali | 4.59 | 1.45 |
| Hindi | 3.86 | 1.61 |
| Maithili | 3.51 | 1.45 |
| Santali | 3.08 | 0.43 |
| English | 4.21 | 4.56 |
| Code | 3.38 | 3.87 |

## Licenses

The corpus has no single license; each subset keeps its source's terms.
Rows from non-commercial, no-derivatives, all-rights-reserved or
unknown-license sources (eBible Limbu/Sunwar/Tamang CC BY-NC-ND, NepTam
CC BY-NC, NepalMandal, OPUS-100, DCAD) are used for training only and must
never be redistributed. Training on non-commercial data may restrict
commercial use of models trained on it. Review that before any commercial use.

Crawling respected robots.txt and opt-outs. Sites that reserve rights against
AI training were excluded.

## Limitations

- Web text skews urban, formal and news-heavy. It is not a reference for any
  language's orthography or usage.
- Minority-language subsets are tiny, repeated, and often dominated by one
  domain (news, Wikipedia stubs, Bible). Newari Wikipedia has many bot stubs.
- No PII filtering or toxicity filtering beyond what upstream pipelines
  (FineWeb-2, FineWeb-Edu) do.
- No native-speaker quality audit yet.

## Rebuild

All steps are scripted in the Akshara repo:

```bash
TOTAL_CHARS=30e9 NEPALI_SHARE=0.12 OUT=data/corpus_v6 HF_REPO=RanjanaLabs/akshara-corpus \
    nohup caffeinate -is scripts/build_corpus.sh > logs/build_v6.log 2>&1 &
```

Full datasheet: `docs/DATASHEET.md` in the Akshara repo.
