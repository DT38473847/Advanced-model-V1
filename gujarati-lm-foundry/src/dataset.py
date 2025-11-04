# src/dataset.py
import torch
from torch.utils.data import Dataset
import sentencepiece as spm
import config

class TextDataset(Dataset):
    """Custom PyTorch Dataset for our text data."""
    def __init__(self, file_path, tokenizer_path, max_seq_len):
        self.max_seq_len = max_seq_len

        # Load the trained tokenizer
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(f'{tokenizer_path}/tokenizer.model')

        # Read the text file and tokenize it
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Encode the entire corpus
        token_ids = self.tokenizer.encode_as_ids(text)

        # Chunk the token IDs into sequences of max_seq_len
        self.chunks = []
        for i in range(0, len(token_ids) - max_seq_len, max_seq_len):
            self.chunks.append(torch.tensor(token_ids[i:i+max_seq_len], dtype=torch.long))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return self.chunks[idx]

def get_dataset():
    """Returns the dataset with parameters from the config file."""
    return TextDataset(
        file_path=config.PROCESSED_DATA_PATH,
        tokenizer_path=config.TOKENIZER_PATH,
        max_seq_len=config.MAX_SEQ_LEN
    )
