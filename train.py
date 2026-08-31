import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import VideoCaptioningModel
from dataset import get_data_loader
import os

def train_model(model, train_loader, val_loader, vocab_size, num_epochs=10, device='cuda'):
    """Train the video captioning model."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore <PAD>
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for batch in train_loader:
            if len(batch) == 3:
                frames, audio_features, captions = batch
                frames = frames.to(device)
                audio_features = audio_features.to(device)
                captions = captions.to(device)
                outputs = model(frames, audio_features, captions[:, :-1], teacher_forcing_ratio=0.5)
            else:
                frames, captions = batch
                frames, captions = frames.to(device), captions.to(device)
                outputs = model(frames, None, captions[:, :-1], teacher_forcing_ratio=0.5)
            
            optimizer.zero_grad()
            loss = criterion(outputs.view(-1, vocab_size), captions[:, 1:].contiguous().view(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    frames, audio_features, captions = batch
                    frames = frames.to(device)
                    audio_features = audio_features.to(device)
                    captions = captions.to(device)
                    outputs = model(frames, audio_features, captions[:, :-1], teacher_forcing_ratio=0.0)
                else:
                    frames, captions = batch
                    frames, captions = frames.to(device), captions.to(device)
                    outputs = model(frames, None, captions[:, :-1], teacher_forcing_ratio=0.0)
                
                loss = criterion(outputs.view(-1, vocab_size), captions[:, 1:].contiguous().view(-1))
                val_loss += loss.item()

        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')

    return model