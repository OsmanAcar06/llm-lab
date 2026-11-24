# llm-lab

Hands-on experiments with small open LLMs, built alongside my university course on Large Language Models (YZM 423). Each notebook takes a topic from the course and goes one step further: measuring, comparing and explaining instead of only running the model.

| # | Experiment | Course topic | Status |
|---|---|---|---|
| 01 | Decoding strategies: greedy vs. temperature / top-k / top-p on Phi-3 | Week 1, 3 | planned |
| 02 | Quantization benchmark: bf16 vs. 8-bit vs. 4-bit (VRAM, speed, quality) | Week 1, 3 | planned |
| 03 | [Turkish tokenization](notebooks/03_turkish_tokenization.ipynb): how much more do LLM tokenizers charge for Turkish? | Week 2 | ✅ done |

---

## 03 — The "Turkish token tax"

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OsmanAcar06/llm-lab/blob/main/notebooks/03_turkish_tokenization.ipynb)

**Question:** When the *same content* is written in Turkish instead of English, how many more tokens does each tokenizer need?

This matters because LLMs work in tokens: context window, generation time and API cost all scale with token count. A tokenizer that splits Turkish into more pieces gives Turkish users a shorter effective context, slower generation and higher cost on the same model.

### Setup

- **Data:** [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) `en-tr` test split (parallel sentences), keeping pairs with at least 5 words on both sides (1,035 of 2,000 pairs).
- **Tokenizers (9):** Phi-3, GPT-2, GPT-4 (cl100k), GPT-4o (o200k), Llama-3.2, Qwen2.5, Gemma-2, mBERT, and BERTurk (a Turkish-only tokenizer used as a reference).
- **Metrics:**
  - `fertility`: tokens per word
  - `tr_en_ratio`: Turkish tokens / English tokens for the same content (**main metric**, 1.0 = equal cost)
  - `chars_per_token`: compression
  - `context_loss_%`: share of a 4096-token context lost to the extra Turkish tokens, `(1 − 1/ratio) × 100`

Special tokens (`[CLS]`, `<s>`, …) are excluded from all counts (`add_special_tokens=False`).

### Results

| Tokenizer | Vocab | TR fertility | EN fertility | **TR/EN ratio** | TR chars/token | EN chars/token | Context loss (4k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERTurk | 32,000 | 1.60 | 2.06 | **0.56** | 4.36 | 2.55 | −77.7% |
| Gemma-2 | 256,000 | 2.08 | 1.33 | **1.13** | 3.35 | 3.93 | 11.5% |
| mBERT | 119,547 | 2.36 | 1.45 | **1.18** | 2.95 | 3.61 | 15.1% |
| Llama-3.2 | 128,256 | 2.14 | 1.30 | **1.19** | 3.25 | 4.03 | 16.2% |
| GPT-4o | 200,000 | 2.16 | 1.30 | **1.20** | 3.22 | 4.03 | 16.9% |
| Qwen2.5 | 151,665 | 2.44 | 1.31 | **1.35** | 2.86 | 4.01 | 26.0% |
| GPT-4 | 100,263 | 2.81 | 1.31 | **1.55** | 2.48 | 4.01 | 35.6% |
| Phi-3 | 32,011 | 3.40 | 1.46 | **1.69** | 2.05 | 3.59 | 40.7% |
| GPT-2 | 50,257 | 3.47 | 1.30 | **1.93** | 2.01 | 4.02 | 48.1% |

<p align="center">
  <img src="results/tr_en_ratio.png" width="48%">
  <img src="results/vocab_vs_fertility.png" width="48%">
</p>

### Key findings

1. **Every multilingual or English-centric tokenizer charges extra for Turkish**, from +13% (Gemma-2) to +93% (GPT-2).
2. **For Phi-3, 41% of the 4k context is lost.** 4096 Turkish tokens carry roughly the content of 2428 English tokens. Generation of the same answer also needs ~1.7× more steps.
3. **Vocabulary size helps, but its content matters more.** Phi-3 and BERTurk have the same vocabulary size (~32K) yet sit at opposite ends (Turkish fertility 3.40 vs. 1.60). Llama-3.2 (128K) beats the larger Qwen2.5 (152K) on Turkish.
4. **GPT-4 → GPT-4o cut Turkish token count by ~23%** (2.48 → 3.22 chars/token) while English stayed the same (4.01 → 4.03): the extra vocabulary went to non-English languages.
5. **English tokenization is saturated.** Modern tokenizers all reach ~1.30 tokens/word and ~4 chars/token on English; the differences between them come almost entirely from Turkish.
6. **The cause is the tokenizer's training data, not the language.** The Turkish-trained BERTurk reverses the effect: Turkish becomes cheaper (0.56) and English gets the worst fertility in the table (2.06).
7. **Fertility alone overstates the gap.** Across all rows, the Turkish translations use ~28% fewer words than the English originals (agglutination), which is why the per-token ratio is the fairer metric.

### Limitations

- A single dataset; OPUS-100 is partly built from noisy sources such as subtitles.
- Words are counted with whitespace splitting, so punctuation sticks to words (this affects both languages equally).
- This measures tokenization efficiency, not model quality on Turkish.
- The context-loss column applies Phi-3's 4096 limit to every tokenizer as a hypothetical comparison; BERTurk is an encoder with a 512-token limit.

---

## Repository structure

```
llm-lab/
├── notebooks/      # one notebook per experiment
├── results/        # CSV results and figures
└── README.md
```

## How to run

Open a notebook in Google Colab with the badge above and run all cells. Notebook 03 runs on a CPU runtime; notebooks 01–02 need a GPU runtime.

## References

- Rust et al. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL.
- Petrov et al. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS.
- Alammar & Grootendorst (2024). *Hands-On Large Language Models.* O'Reilly. (course material)
