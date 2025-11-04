# src/inference.py
import torch
import torch.nn.functional as F
import sentencepiece as spm
import config
from src.model_architecture import get_model

class TextGenerator:
    """A class for generating text using a trained model."""
    def __init__(self, model_path, tokenizer_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model
        self.model = get_model().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

        # Load tokenizer
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(f'{tokenizer_path}/tokenizer.model')

    def generate(self, prompt, max_len=100, top_k=50, temperature=1.0):
        """Generates text from a given prompt."""
        # Encode the prompt
        input_ids = self.tokenizer.encode_as_ids(prompt)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)

        generated_ids = input_ids

        with torch.no_grad():
            for _ in range(max_len):
                # Get the model's predictions
                output = self.model(input_tensor)

                # Get the logits for the next token
                next_token_logits = output[:, -1, :] / temperature

                # Apply top-k sampling
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_probs = F.softmax(top_k_logits, dim=-1)
                    next_token_id = top_k_indices[0, torch.multinomial(next_token_probs, 1).item()]
                else: # Greedy decoding
                    next_token_id = torch.argmax(next_token_logits, dim=-1)

                # Stop if end-of-sentence token is generated
                if next_token_id.item() == self.tokenizer.eos_id():
                    break

                # Add the new token to the sequence
                generated_ids.append(next_token_id.item())
                input_tensor = torch.cat([input_tensor, next_token_id.unsqueeze(0).unsqueeze(0)], dim=1)

        # Decode the generated sequence
        return self.tokenizer.decode_ids(generated_ids)

if __name__ == '__main__':
    # Example usage:
    generator = TextGenerator(
        model_path="models/checkpoints/final_model.pt",
        tokenizer_path=config.TOKENIZER_PATH
    )

    prompt = "આ એક સુંદર દિવસ છે" # "This is a beautiful day"
    generated_text = generator.generate(prompt, max_len=50)
    print(f"Prompt: {prompt}")
    print(f"Generated Text: {generated_text}")
