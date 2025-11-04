# config.py

# Data paths
RAW_DATA_PATH = "data/raw_data.txt"
PROCESSED_DATA_PATH = "data/cleaned_corpus.txt"
TOKENIZER_PATH = "models/tokenizer"

# Tokenizer settings
VOCAB_SIZE = 10000
TOKENIZER_MODEL_TYPE = "bpe"

# Model architecture
D_MODEL = 512
N_LAYERS = 6
N_HEADS = 8
DROPOUT = 0.1
MAX_SEQ_LEN = 256

# Training parameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
NUM_EPOCHS = 10
GRADIENT_ACCUMULATION_STEPS = 4
SAVE_CHECKPOINT_STEPS = 1000
LOG_STEPS = 100
