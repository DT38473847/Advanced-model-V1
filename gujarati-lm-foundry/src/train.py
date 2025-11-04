# src/train.py
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

import config
from src.model_architecture import get_model
from src.dataset import get_dataset

def train_model():
    """Main function to train the model."""
    print("Starting model training...")

    # --- 1. Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create checkpoint directory
    checkpoint_dir = "models/checkpoints"
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    # --- 2. Load Data ---
    print("Loading dataset...")
    dataset = get_dataset()
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    print(f"Dataset size: {len(dataset)} samples")

    # --- 3. Initialize Model, Optimizer, and Loss ---
    print("Initializing model...")
    model = get_model().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler() # For mixed-precision training

    # Add a learning rate scheduler
    scheduler = OneCycleLR(optimizer, max_lr=config.LEARNING_RATE, steps_per_epoch=len(dataloader), epochs=config.NUM_EPOCHS)


    # --- 4. Training Loop ---
    print("Starting training loop...")
    total_steps = 0
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        epoch_loss = 0

        # Using tqdm for a progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")

        for i, batch in enumerate(pbar):
            # Prepare data
            inputs = batch.to(device)
            # Targets are the inputs shifted by one position
            targets = torch.roll(inputs, shifts=-1, dims=1)

            # Forward pass with mixed precision
            with autocast():
                outputs = model(inputs)
                # Reshape for CrossEntropyLoss: (batch_size * seq_len, vocab_size)
                loss = criterion(outputs.view(-1, config.VOCAB_SIZE), targets.view(-1))

            # Backward pass and optimization
            scaler.scale(loss).backward()

            if (i + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                total_steps += 1

                # Log progress
                if total_steps % config.LOG_STEPS == 0:
                    pbar.set_postfix({
                        "Loss": f"{loss.item():.4f}",
                        "LR": f"{optimizer.param_groups[0]['lr']:.6f}",
                        "Steps": total_steps
                    })

                # Save checkpoint
                if total_steps % config.SAVE_CHECKPOINT_STEPS == 0:
                    checkpoint_path = os.path.join(checkpoint_dir, f"model_step_{total_steps}.pt")
                    torch.save(model.state_dict(), checkpoint_path)
                    print(f"\nCheckpoint saved to {checkpoint_path}")

            epoch_loss += loss.item()

        print(f"\nEnd of Epoch {epoch+1}, Average Loss: {epoch_loss / len(dataloader):.4f}")

    print("Training complete.")
    # Save the final model
    final_model_path = os.path.join(checkpoint_dir, "final_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to {final_model_path}")

if __name__ == "__main__":
    train_model()
