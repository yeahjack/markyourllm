# Mark Your LLM: Detecting the Misuse of Open-Source Large Language Models via Watermarking

**Note: The code in this repository is currently incomplete and under development.**

This repository contains the code and resources for the paper "Mark Your LLM: Detecting the Misuse of Open-Source Large Language Models via Watermarking".

## Project Structure

The repository is organized as follows:

```
/
├── config/                  # Configuration files for experiments (e.g., training, watermarking schemes)
├── kth_watermark/           # Submodule for the KTH watermarking scheme
├── LLaMA-Factory/           # Submodule for the LLaMA-Factory for model fine-tuning
├── LLM_Watermark/           # Implementations of various watermarking algorithms (AAR, KGW, KTH)
├── lm-watermarking/         # Submodule for the "lm-watermarking" project by Kirchenbauer et al.
├── scripts/                 # Helper scripts for running experiments and generation
├── utils/                   # Utility functions for model loading, datasets, and watermarking
│
├── c4_dataset.py            # Script for handling the C4 dataset
├── logits_training.py       # Main script for logits-based watermark training
├── text_training.py         # Main script for text-based watermark training
├── watermark_processor.py   # Core logic for the watermarking processor
├── watermark_and_detect.py  # Script for applying and detecting watermarks
├── efficient_watermarked_text_generation.py # Script for efficient generation of watermarked text
└── test_watermark_generated_text.py         # Scripts for testing and evaluation
```

## Core Scripts

- **`logits_training.py` / `text_training.py`**: Scripts for training the watermarking models.
- **`watermark_processor.py`**: Contains the main classes and logic for applying the watermark during text generation.
- **`watermark_and_detect.py`**: A script to demonstrate the end-to-end process of embedding a watermark and later detecting it in a given text.
- **`efficient_watermarked_text_generation.py`**: Provides an optimized pipeline for generating large volumes of watermarked text.
- **`test_watermark_generated_text.py`**: Contains evaluation scripts to measure the effectiveness and robustness of the watermarks.
