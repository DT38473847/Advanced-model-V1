# src/tokenizer_trainer.py
import os
import sentencepiece as spm
import config

def train_tokenizer():
    """Trains a SentencePiece tokenizer on the cleaned corpus."""
    print("Training tokenizer...")

    # Ensure the output directory exists
    if not os.path.exists(config.TOKENIZER_PATH):
        os.makedirs(config.TOKENIZER_PATH)

    # SentencePiece training command
    command = (
        f'--input={config.PROCESSED_DATA_PATH} '
        f'--model_prefix={os.path.join(config.TOKENIZER_PATH, "tokenizer")} '
        f'--vocab_size={config.VOCAB_SIZE} '
        f'--model_type={config.TOKENIZER_MODEL_TYPE} '
        '--character_coverage=1.0 '
        '--user_defined_symbols=<pad>,<s>,</s>,<unk>'
    )

    spm.SentencePieceTrainer.train(command)
    print("Tokenizer training complete.")
    print(f"Tokenizer model saved to {config.TOKENIZER_PATH}")

if __name__ == "__main__":
    train_tokenizer()
