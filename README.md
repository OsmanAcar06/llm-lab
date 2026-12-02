# llm-lab

Hands-on experiments with small open LLMs, built alongside my university course on Large Language Models (YZM 423). Each notebook takes a topic from the course and goes one step further: measuring, comparing and explaining instead of only running the model.

| # | Experiment | Course topic | Status |
|---|---|---|---|
| 01 | [Decoding strategies](notebooks/01_decoding_experiments.ipynb): greedy vs. temperature / top-k / top-p, in Turkish and English | Week 1, 3 | ✅ done |
| 02 | [Quantization benchmark](notebooks/02_quantization_benchmark.ipynb): 16-bit vs. 8-bit vs. 4-bit (memory, speed, quality, Turkish vs. English) | Week 1, 3 | ✅ done |
| 03 | [Turkish tokenization](notebooks/03_turkish_tokenization.ipynb): how much more do LLM tokenizers charge for Turkish? | Week 2 | ✅ done |
| 04 | [Training a Turkish tokenizer](notebooks/04_train_turkish_tokenizer.ipynb): does the training language or the vocabulary size matter more? | Week 2 | ✅ done |

**The common thread: how a small, English-centric LLM treats Turkish.**
- Its tokenizer splits Turkish into ~1.7× more tokens than the same English content, costing 41% of the context window (03).
- That gap comes from the tokenizer's training data, not the language: a 32K tokenizer trained on mixed data beats Phi-3's in both languages (04).
- Inside the model, the same fragmentation shows up as a 3–4× larger top-p nucleus (less certain next-token predictions), repetition loops at low temperature and drift into other languages (01).
- 4-bit quantization saves 71% of memory at a moderate quality cost, hurting Turkish slightly more than English (02).

---

## 01 — Decoding strategies: greedy, temperature, top-k, top-p

**Question:** Once the model has produced a probability distribution for the next token, how does the way we *pick* from it change the generated text, and does it behave the same in Turkish and English?

### Setup

- **Model:** Phi-3-mini-4k-instruct in bfloat16, RTX 5080 Laptop GPU.
- **Part 1 – distributions:** next-token probabilities for one English and one Turkish sentence start at T = 0.5 / 1.0 / 1.5, with the size of the top-p = 0.9 nucleus.
- **Part 2 – sampling from scratch:** temperature, top-k and top-p filters and a token-by-token generation loop with a KV cache, written without `generate()`.
- **Part 3 – experiment:** 8 strategies × 4 prompts (2 Turkish, 2 English) × 5 samples × 150 tokens, as plain-text continuation (no chat template). Metrics are token-level and compared within each language:
  - **rep-4:** share of repeated 4-grams inside one text (loops)
  - **distinct-2:** share of unique bigrams across the 5 samples (diversity)
  - **self-perplexity:** how likely the model itself finds the generated text at T = 1 (too low = dull, very high = incoherent)

Note: in Hugging Face `generate()`, `top_k` defaults to 50 when `do_sample=True`, so "pure" temperature sampling needs `top_k=0, top_p=1.0` set explicitly.

### Results

**Size of the top-p = 0.9 nucleus (tokens needed to cover 90% of the probability):**

| | T = 0.5 | T = 1.0 | T = 1.5 |
|---|---:|---:|---:|
| English | 8 | 89 | 855 |
| Turkish | 22 | 332 | 3,036 |

**Generation metrics (mean of 2 prompts × 5 samples):**

| Strategy | rep-4 TR | rep-4 EN | distinct-2 TR | distinct-2 EN | self-ppl TR | self-ppl EN |
|---|---:|---:|---:|---:|---:|---:|
| greedy | 0.201 | 0.003 | 0.13 | 0.18 | 2.1 | 1.8 |
| T = 0.5 | **0.263** | 0.029 | 0.56 | 0.78 | 2.3 | 2.1 |
| T = 1.0 | 0.018 | 0.016 | 0.83 | 0.86 | 7.6 | 5.5 |
| T = 1.5 | 0.000 | 0.000 | 1.00 | 1.00 | **6,323** | **5,880** |
| top-k = 10 | 0.088 | 0.011 | 0.65 | 0.82 | 3.5 | 3.0 |
| top-k = 50 | 0.032 | 0.022 | 0.76 | 0.82 | 5.0 | 3.8 |
| top-p = 0.9 | 0.064 | 0.022 | 0.71 | 0.81 | 4.8 | 3.3 |
| T = 0.7 + top-p = 0.9 | 0.141 | 0.021 | 0.59 | 0.80 | 2.6 | 2.1 |

<p align="center">
  <img src="results/decoding_distributions.png" width="80%">
</p>
<p align="center">
  <img src="results/decoding_metrics.png" width="90%">
</p>

### Key findings

1. **Phi-3 is far less certain in Turkish.** At every temperature the Turkish nucleus is 3–4× larger than the English one (332 vs. 89 tokens at T = 1). The most likely English continuations are whole words (`␣stepped`, `␣let`, `␣invited`); the most likely Turkish ones are a bare space and single letters (`␣`, `␣y`, `␣b`, `␣g`): the model is guessing the first letter of the next word. This is notebook 03's fragmentation seen inside the probability distribution.
2. **Repetition loops appear in Turkish, not in English.** Greedy English text does not loop at all (rep-4 = 0.003), but greedy and T = 0.5 Turkish text does (0.20 and 0.26), e.g. the same sentence repeated line after line in a fake "Student / Tutor" dialogue. Low temperature is "safe" in English and degenerate in Turkish.
3. **T = 1.5 destroys both languages.** Self-perplexity jumps from ~5 to ~6,000 and the text becomes a mix of random English, Cyrillic, Chinese and Arabic tokens. Flattening the distribution lets thousands of junk tokens in (3,036 tokens in the Turkish nucleus).
4. **Top-p trims the tail without losing much diversity.** Compared with pure T = 1.0 sampling, top-p = 0.9 lowers self-perplexity from 5.5 to 3.3 (EN) and 7.6 to 4.8 (TR) while distinct-2 drops only slightly. The common T = 0.7 + top-p = 0.9 setting gives the most fluent English with high diversity; in Turkish it already brings back some repetition (0.14).
5. **There is no single best setting across languages.** The temperature that keeps English fluent and varied pushes Turkish into loops, and the temperature that breaks the Turkish loops makes Turkish incoherent. Settings tuned on English do not transfer.
6. **Phi-3's training data shows through in Turkish.** Turkish continuations at every setting often drift into English, Spanish, code or Q&A templates ("### Input", "Student:", "# Answer"), consistent with the weak Turkish answers in notebook 02.

### Limitations

- 2 prompts per language and 5 samples per strategy: the trends are clear, but individual numbers are noisy.
- All metrics are token-level. Turkish uses ~1.7× more tokens for the same content, so absolute values are not comparable across languages, only the trends across strategies.
- `min_new_tokens` blocks the end-of-sequence token so every sample has exactly 150 tokens; this slightly changes the distribution near natural endings.

---

## 02 — Quantization benchmark: Phi-3 in 16-bit, 8-bit and 4-bit

**Question:** How much memory does quantization save, what does it cost in speed and quality, and does it hurt Turkish more than English?

### Setup

- **Model:** Phi-3-mini-4k-instruct (3.8B parameters), loaded three times with bitsandbytes:
  - **16-bit:** bfloat16 baseline
  - **8-bit:** LLM.int8()
  - **4-bit NF4:** NormalFloat-4 with double quantization (QLoRA setup), bfloat16 compute
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (16 GB), Windows 11, performance mode, on AC power.
- **Metrics:**
  - **Memory:** model footprint and peak GPU memory during the run
  - **Speed:** tokens per second when generating exactly 128 tokens (greedy, mean of 3 runs after a warm-up)
  - **ARC-Challenge:** accuracy on 300 test questions, scored by log-likelihood (the answer choice with the highest mean log-probability per token)
  - **Perplexity:** on 300 parallel Turkish and English sentences from OPUS-100 (the data of notebook 03). Values are compared only within each language, against its own 16-bit baseline.

### Results

| Config | Model memory | Peak memory | Speed | ARC-Challenge | Perplexity TR | Perplexity EN |
|---|---:|---:|---:|---:|---:|---:|
| 16-bit | 7.64 GB | 9.59 GB | 39.9 tok/s | 51.7% | 38.57 | 36.84 |
| 8-bit | 4.02 GB (−47%) | 5.97 GB | 7.9 tok/s (0.20×) | 55.3% | 40.46 (+4.9%) | 38.67 (+5.0%) |
| 4-bit NF4 | 2.21 GB (−71%) | 4.21 GB | 33.4 tok/s (0.83×) | 52.3% | 51.75 (+34.2%) | 48.49 (+31.6%) |

<p align="center">
  <img src="results/quantization_overview.png" width="70%">
</p>
<p align="center">
  <img src="results/quantization_tr_vs_en.png" width="48%">
</p>

### Key findings

1. **The memory savings are fully explained by what stays in 16-bit.** bitsandbytes quantizes only the linear layers; the embedding table and `lm_head` (2 × 32,064 × 3,072 ≈ 197M parameters, 0.39 GB) stay in bfloat16. Quantizing the remaining ~3.62B parameters to 1 byte or half a byte gives 4.02 GB and 2.21 GB, matching the measured footprints. That is why the savings are 47% and 71% instead of the theoretical 50% and 75%.
2. **Smaller is not faster.** 4-bit runs at 0.83× the speed of 16-bit, because the weights have to be dequantized to bfloat16 for every matrix multiplication. 8-bit is 5× slower: LLM.int8() splits each multiplication into an int8 part and a 16-bit part for outlier features, and on this setup it also casts inputs from bfloat16 to float16 at every call. Quantization here buys **memory**, not speed.
3. **8-bit is nearly lossless, 4-bit is not free.** Perplexity rises by ~5% with 8-bit and by ~32–34% with 4-bit, in both languages.
4. **ARC differences are within noise.** With 300 questions the 95% confidence interval is about ±5.7 points, so 51.7%, 55.3% and 52.3% are statistically indistinguishable. Perplexity detected a quality loss that the multiple-choice benchmark could not.
5. **Turkish is hurt only slightly more than English, and only at 4-bit** (+34.2% vs. +31.6%; equal at 8-bit). The direction matches the multilingual-quantization literature, but the gap is small and comes from 300 sentences, so it is weak evidence.
6. **Phi-3's Turkish is weak at every precision.** All three configs answer the English question correctly and almost word for word the same. The Turkish answers are incoherent even in 16-bit ("veri kümne kümesi içerisindeki değerleri kümesinin kümesinin..."), so quantization has little left to break. The Turkish answers were also cut off at the 100-token limit while the English ones finished: the token tax from notebook 03 in action.
7. **Practical takeaway:** 4-bit brings peak memory from 9.6 GB to 4.2 GB, so the same model fits on a 6–8 GB GPU at a moderate quality cost.

### Limitations

- One GPU, one model, 300 ARC questions and 300 sentence pairs per language.
- Perplexity is measured on short, partly noisy subtitle sentences without context, so the absolute values are high; only the relative changes are meaningful.
- Speeds are for a laptop GPU and batch size 1; other hardware can rank the configs differently.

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

## 04 — Training our own Turkish tokenizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OsmanAcar06/llm-lab/blob/main/notebooks/04_train_turkish_tokenizer.ipynb)

Notebook 03 suggested that the Turkish penalty comes from the tokenizer's training data, not from the vocabulary size. Here we test that directly by training byte-level BPE tokenizers from scratch (the same algorithm as GPT-2/GPT-4/Llama 3).

### Setup

- **Training data:** first 200,000 sentence pairs of the OPUS-100 `en-tr` **train** split.
- **Evaluation data:** the same 1,035 **test** pairs as notebook 03 (never seen during training).
- **Experiment 1 – vocabulary size:** Turkish-only tokenizers with 4K, 8K, 16K, 32K and 64K tokens.
- **Experiment 2 – training language (controlled):** three 32K tokenizers trained on the same amount of data (200K sentences): English-only, Turkish-only, and a 50/50 mix. Only the language of the data changes.

Each tokenizer trains in about 5 seconds on a Colab CPU.

### Results

**Same vocabulary size (32K), different training data:**

| Tokenizer | Vocab | Trained on | TR fertility | EN fertility | **TR/EN ratio** | Context loss (4k) |
|---|---:|---|---:|---:|---:|---:|
| EN-32K (ours) | 32,000 | English | 3.55 | 1.31 | **1.95** | 48.9% |
| Phi-3 | 32,011 | mostly English | 3.40 | 1.46 | **1.69** | 40.7% |
| Mixed-32K (ours) | 32,000 | 50% TR + 50% EN | 1.60 | 1.36 | **0.85** | −17.8% |
| TR-32K (ours) | 32,000 | Turkish | 1.53 | 2.02 | **0.55** | −82.5% |
| BERTurk | 32,000 | Turkish | 1.60 | 2.06 | **0.56** | −77.7% |
| GPT-4o | 200,000 | multilingual | 2.16 | 1.30 | **1.20** | 16.9% |

**Vocabulary size (Turkish-only training):**

| Vocab | 4K | 8K | 16K | 32K | 64K |
|---|---:|---:|---:|---:|---:|
| TR fertility | 2.07 | 1.84 | 1.66 | 1.53 | 1.46 |
| EN fertility | 2.78 | 2.50 | 2.24 | 2.02 | 1.82 |

<p align="center">
  <img src="results/bpe_training_language.png" width="48%">
  <img src="results/bpe_vocab_size.png" width="48%">
</p>

### Key findings

1. **The training language decides the result.** With size, algorithm and data amount fixed, the TR/EN ratio goes from 1.95 (English data) to 0.55 (Turkish data), a 3.5× swing.
2. **A mixed 32K vocabulary beats Phi-3's 32K vocabulary in both languages:** Turkish fertility 1.60 vs. 3.40 and English 1.36 vs. 1.46. Phi-3's 41% context loss on Turkish is a design choice of its tokenizer, not a limit of a 32K vocabulary.
3. **Our 5-second TR-32K matches BERTurk** (ratio 0.55 vs. 0.56), and our EN-32K behaves like Phi-3. The experiment reproduces both ends of notebook 03.
4. **Diminishing returns from vocabulary size.** Each doubling helps Turkish less: −0.23, −0.18, −0.13, −0.07 tokens/word. Even the 4K Turkish tokenizer (2.07) splits Turkish more efficiently than Phi-3 (3.40) and GPT-4o with 200K tokens (2.16).
5. **In byte-level BPE, the first thing a Turkish tokenizer learns is the Turkish alphabet.** `ı, ü, ş, ğ, ç, ö` are two bytes in UTF-8, so the first merges join them into single characters. Frequent pieces such as `yor`, `lar`, `ın` and `▁bir` come next. The English tokenizer starts with `▁the`, `ing`, `▁you`.
6. **Fewer tokens ≠ linguistically correct splits.** TR-32K splits *gidebileceklermiş* almost along morpheme boundaries (`gide | bil | ecekler | miş`), but it also stores whole suffix chains as one token (`ev | lerimizden`). BPE learns frequency, not grammar.

### Limitations

- **In-domain advantage:** our tokenizers were trained on the same corpus (OPUS-100) as the evaluation data, while Phi-3, BERTurk and GPT-4o were trained on general text. The absolute numbers for our tokenizers are therefore optimistic; the comparison *between* our three 32K tokenizers is fair because they share this advantage.
- We measure tokenization efficiency only. A model would need to be trained (or adapted) with these tokenizers to see the effect on quality.

---

## Repository structure

```
llm-lab/
├── notebooks/      # one notebook per experiment
├── results/        # CSV results and figures
└── README.md
```

## How to run

Open a notebook in Google Colab with the badge above and run all cells. Notebooks 03 and 04 run on a CPU runtime. Notebooks 01 and 02 need an NVIDIA GPU with at least ~10 GB of memory for the 16-bit baseline (it was run locally on an RTX 5080 Laptop GPU; Colab L4/A100 also work). If you run it on Windows with a recent `transformers`, keep `use_kernels=False` in `load_model` (the Hub kernels need Triton, which is not available on Windows).

## References

- Sennrich et al. (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL.
- Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration.* ICLR.
- Fan et al. (2018). *Hierarchical Neural Story Generation.* ACL.
- Welleck et al. (2020). *Neural Text Generation with Unlikelihood Training.* ICLR.
- Li et al. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models.* NAACL.
- Dettmers et al. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Marchisio et al. (2024). *How Does Quantization Affect Multilingual LLMs?* Findings of EMNLP.
- Clark et al. (2018). *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.*
- Rust et al. (2021). *How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models.* ACL.
- Petrov et al. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS.
- Alammar & Grootendorst (2024). *Hands-On Large Language Models.* O'Reilly. (course material)
