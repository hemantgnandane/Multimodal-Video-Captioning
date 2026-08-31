import torch
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from model import VideoCaptioningModel
from dataset import get_data_loader

def evaluate_model(model, data_loader, idx2word, device='cuda'):
    """Evaluate the model using BLEU and METEOR scores."""
    model = model.to(device)
    model.eval()
    references = []
    hypotheses = []

    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                frames, audio_features, captions = batch
                frames = frames.to(device)
                audio_features = audio_features.to(device)
                captions = captions.to(device)
                predicted_captions = model.generate_caption(frames, audio_features)
            else:
                frames, captions = batch
                frames, captions = frames.to(device), captions.to(device)
                predicted_captions = model.generate_caption(frames)

            for pred, ref in zip(predicted_captions, captions):
                # Convert indices to words
                pred_words = [idx2word.get(idx.item(), '<UNK>') for idx in pred if idx.item() in idx2word]
                ref_words = [idx2word.get(idx.item(), '<UNK>') for idx in ref if idx.item() in idx2word]
                
                # Remove special tokens
                pred_words = [w for w in pred_words if w not in ['<PAD>', '<SOS>', '<EOS>']]
                ref_words = [w for w in ref_words if w not in ['<PAD>', '<SOS>', '<EOS>']]
                
                if pred_words and ref_words:
                    hypotheses.append(pred_words)
                    references.append([ref_words])

    # Compute BLEU scores
    bleu_1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0))
    bleu_4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25))

    # Compute METEOR score
    meteor_scores = [meteor_score([ref[0]], hyp) for ref, hyp in zip(references, hypotheses)]
    avg_meteor = sum(meteor_scores) / len(meteor_scores)

    print(f"BLEU-1: {bleu_1:.4f}, BLEU-4: {bleu_4:.4f}, METEOR: {avg_meteor:.4f}")