# src/data_preprocessor.py
import os
import re
from datasets import load_dataset
from tqdm import tqdm
import config

# Constants
MIN_SENT_LEN = 5
MAX_SENT_LEN = 1024

def is_gujarati(char):
    """Checks if a character is a Gujarati character."""
    return '\u0A80' <= char <= '\u0AFF'

def clean_text(text):
    """Cleans a single string of text."""
    # Keep only Gujarati characters and essential punctuation
    text = ''.join([char for char in text if is_gujarati(char) or char in ' .,?!'])
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def download_and_process_data():
    """Downloads, processes, and saves the dataset."""
    print("Downloading dataset...")
    # Load a sample of the dataset
    dataset = load_dataset("Jayveersinh-Raj/Gujarati-correct-incorrect-sent", split='train')

    # Ensure the output directory exists
    output_dir = os.path.dirname(config.PROCESSED_DATA_PATH)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Processing data and saving to {config.PROCESSED_DATA_PATH}...")
    with open(config.PROCESSED_DATA_PATH, 'w', encoding='utf-8') as f:
        # Using tqdm for a progress bar
        for example in tqdm(dataset, desc="Processing sentences"):
            # Process both correct and incorrect sentences to build a larger corpus
            for sentence_type in ['correct', 'incorrect']:
                sentence = example[sentence_type]
                if sentence:
                    cleaned = clean_text(sentence)
                    # Filter by length
                    if MIN_SENT_LEN <= len(cleaned.split()) <= MAX_SENT_LEN:
                        f.write(cleaned + '\n')
    print("Data processing complete.")

if __name__ == "__main__":
    download_and_process_data()
