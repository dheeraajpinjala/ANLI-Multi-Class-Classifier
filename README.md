# ANLI Round 2 - Multi-class NLI Classification

3-way classification (entailment, neutral, contradiction) on the adversarial NLI Round 2 dataset.

## Results

| Model | Approach | Test F1 |
|-------|----------|---------|
| roberta-base | fine-tuned, weighted CE | 43.5% |
| ynie/roberta-large | fine-tuned, focal loss | 49.4% |
| ModernBERT-large-nli | zero-shot | 51.0% |
| DeBERTa-v3-base (Laurer) | zero-shot | 54.5% |
| DeBERTa-v3-base (Laurer) | fine-tuned, focal loss | 53.0% |
| **finecat-nli-l** | **zero-shot** | **56.9%** |

Best result: dleemiller/finecat-nli-l at 56.9% test F1 (zero-shot).

## Key Findings

1. NLI pretraining matters more than model size. DeBERTa-v3-base (184M) beats ynie/roberta-large (355M).
2. Data curation beats fine-tuning. finecat-nli-l trained on curated data outperforms all fine-tuned models.
3. Fine-tuning on R2 alone can overfit. DeBERTa dev improved to 57.5% but test dropped to 53.0%.

## Setup

```bash
pip install -r requirements.txt
```

Notebooks are designed for Google Colab with a T4 GPU. The dataset loads directly from HuggingFace (`facebook/anli`).

## Author

Dheeraaj Pinjala - MS Computer Science, Northeastern University
# ANLI-Multi-Class-Classifier
