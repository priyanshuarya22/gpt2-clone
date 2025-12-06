# GPT-2-style small model (gpt2_clone)

A compact educational GPT-style implementation and notebook for pretraining and supervised fine-tuning on local text data (Project Gutenberg) and Alpaca-style instruction data. The project demonstrates dataset download/preprocessing, a simple transformer model, tokenization with `tiktoken`, and training/evaluation loops in a Jupyter notebook.

## Quick Start

- **Open:** Launch the notebook [Custom_LLM.ipynb](Custom_LLM.ipynb) in Jupyter or VS Code.
- **Run:** Execute cells in order. The notebook includes dataset download, preprocessing, pretraining and supervised fine-tuning sections.

## Requirements

- **Python:** 3.8+
- **Key packages:** `torch`, `tiktoken`, `tqdm`, `matplotlib`
- **Suggested pip install:**
    - `pip install torch tiktoken tqdm matplotlib`

## Dataset

- **Project Gutenberg:** notebook downloads the official [txt-files.tar.zip](txt-files.tar.zip) feed and extracts plain text files into [raw](gutenberg/data/raw).
- **Alpaca-style instruction data:** downloaded into `instruction-data.json` for supervised fine-tuning.

## Preprocessing

- Run the preprocessing section in [Custom_LLM.ipynb](Custom_LLM.ipynb) to:
    - strip Project Gutenberg headers/footers,
    - filter non-English files,
    - combine many small `.txt` files into `gutenberg_preprocessed/combined_*.txt` separated by `<|endoftext|>`.

## Training & Fine-tuning

- Notebook defines:
    - a compact transformer `GPTModel`,
    - pretraining loop that streams combined book files,
    - instruction SFT loop using Alpaca-style dataset.
- **Checkpoints:** saved to `model_checkpoints/` (the notebook creates this dir).

## Evaluation & Generation

- Use `generate(...)` and `generate_and_print_sample(...)` helpers in the notebook.
- The notebook writes model responses into `instruction-data-with-response.json` for test examples.

## Saving & Resuming

- Save full resume checkpoint (recommended):

```python
torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict()}, 'checkpoint.pth')
```

## Notes & Attribution

- **Project Gutenberg:** The dataset contains public-domain and other works. Respect the Project Gutenberg usage policy and local laws. The notebook strips Gutenberg headers but does not change copyright status.
- **Alpaca dataset:** Downloaded from the `tatsu-lab/stanford_alpaca` repo for instructional examples; follow that dataset's license and attribution.
- **Performance:** This is an educational implementation; for production-scale training use optimized libraries (FlashAttention, DeepSpeed, Hugging Face Transformers).