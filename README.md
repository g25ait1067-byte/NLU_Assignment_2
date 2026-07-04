# Sanskrit → English Neural Machine Translation

**G25AIT1067 | NLU Assignment 2 | IIT Jodhpur**

Fine-tuning IndicTrans2 (200M parameters) with LoRA adapters for Sanskrit-to-English translation.

## Results

| Metric | Value |
|--------|-------|
| Dev BLEU (NLTK equivalent) | 0.2695 |
| Dev BERTScore F1 | 0.5713 |
| Test inference time | 106.2 s (1000 sentences) |
| Total parameters | 211,780,608 |
| Trained parameters (LoRA) | 7,077,888 (3.23%) |

## Approach

- **Base model:** `ai4bharat/indictrans2-indic-en-dist-200M`
- **Adaptation:** LoRA (r=32, α=64) on q_proj, v_proj, k_proj, out_proj
- **Preprocessing:** IndicProcessor (IndicTransToolkit) for Devanagari normalization
- **Training:** 10 epochs, AdamW lr=2e-5, batch size 4, best checkpoint by dev BLEU
- **Decoding:** Beam search (beam=5, length_penalty=1.1, repetition_penalty=1.1)
- **Post-training:** LoRA adapters merged into base weights via merge_and_unload()

## Files

| File | Description |
|------|-------------|
| `G25AIT1067_NLU_2.ipynb` | Full pipeline: data loading, LoRA fine-tuning, evaluation, submission |
| `submission.csv` | Test set predictions — columns Source_id, Sentence_en (UTF-8) |
| `metrics.json` | All evaluation metrics |
| `G25AIT1067_NLU_Report.pdf` | Report |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

Run on Google Colab with T4 GPU. Mount Google Drive before running — model checkpoints save to Drive automatically.

## Pre-trained Models Disclosed

- `ai4bharat/indictrans2-indic-en-dist-200M` — base translation model, fine-tuned via LoRA on the provided dataset only
- `roberta-large` — used by bert-score library for evaluation only, not part of the translation model

No external datasets or translation APIs were used.
