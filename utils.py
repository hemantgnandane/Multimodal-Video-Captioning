import cv2
import numpy as np
import torch

def preprocess_video(video_path, max_frames=16, transform=None):
    """Preprocess a single video for inference."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = np.linspace(0, frame_count-1, max_frames, dtype=int)

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

    cap.release()

    if transform:
        frames = [transform(frame) for frame in frames]
    frames = torch.stack(frames)  # [max_frames, C, H, W]
    return frames.unsqueeze(0)  # [1, max_frames, C, H, W]

def decode_caption(caption_indices, idx2word):
    """Convert caption indices to readable text."""
    words = [idx2word.get(idx.item(), '<UNK>') for idx in caption_indices if idx.item() in idx2word]
    words = [w for w in words if w not in ['<PAD>', '<SOS>', '<EOS>']]
    return ' '.join(words)
