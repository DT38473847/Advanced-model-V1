# Gujarati LM Foundry

This project provides a complete, production-ready pipeline for pre-training a Transformer-based language model for the Gujarati language from scratch. The goal is to create a foundational model that can be fine-tuned for a variety of downstream NLP tasks.

## Features

- **End-to-End Pipeline:** From data preprocessing to text generation.
- **Scalable:** Built with modern tools like PyTorch, Hugging Face Datasets, and Accelerate.
- **Easy to Use:** The entire pipeline can be run from a single Jupyter notebook.
- **Configurable:** All hyperparameters are centralized in `config.py`.

## Project Structure

```
gujarati-lm-foundry/
├── .gitignore
├── README.md
├── requirements.txt
├── config.py
├── data/
│   └── .gitkeep
├── notebooks/
│   └── 01_Run_Full_Pipeline.ipynb
└── src/
    ├── __init__.py
    ├── data_preprocessor.py
    ├── tokenizer_trainer.py
    ├── model_architecture.py
    ├── dataset.py
    ├── train.py
    └── inference.py
```

## Getting Started

### Prerequisites

- Python 3.7 or higher
- `pip` for package installation

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/gujarati-lm-foundry.git
    cd gujarati-lm-foundry
    ```

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run the Pipeline

The easiest way to run the entire pipeline is by using the provided Jupyter notebook.

1.  **Start Jupyter Lab or Jupyter Notebook:**
    ```bash
    jupyter lab
    # or
    jupyter notebook
    ```

2.  **Open the notebook:**
    Navigate to `notebooks/01_Run_Full_Pipeline.ipynb`.

3.  **Run the cells:**
    Execute the cells in the notebook sequentially to run the following steps:
    - Data Preprocessing
    - Tokenizer Training
    - Model Training
    - Inference (Text Generation)

## File Descriptions

- **`config.py`**: Central configuration file for all hyperparameters.
- **`src/data_preprocessor.py`**: Downloads and cleans the text data.
- **`src/tokenizer_trainer.py`**: Trains a BPE tokenizer on the cleaned corpus.
- **`src/model_architecture.py`**: Defines the decoder-only Transformer model.
- **`src/dataset.py`**: Custom PyTorch Dataset for loading and preparing the data.
- **`src/train.py`**: The main training script.
- **`src/inference.py`**: Script for generating text from a trained model.

## Future Work

This foundational model can be fine-tuned for various tasks, including:
- Grammatical Error Correction
- Text Summarization
- Question Answering
- Logical Reasoning
