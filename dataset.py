import fiftyone as fo
import fiftyone.zoo as foz
import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from nltk.tokenize import word_tokenize
import nltk
import librosa
import torchvggish

nltk.download('punkt')

class KineticsMultimodalDataset(Dataset):
    def __init__(self, dataset_dir, split='train', max_frames=16, transform=None):
        self.dataset_dir = dataset_dir
        self.split = split
        self.max_frames = max_frames
        self.transform = transform
        self.vocabulary = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.word2idx = {}
        self.idx2word = {}
        self.max_caption_length = 10
        self.vggish = torchvggish.VGGish().eval()  # Load VGGish model

        # Load Kinetics dataset
        self.dataset = foz.load_zoo_dataset(
            "kinetics-400",
            split=split,
            dataset_dir=dataset_dir,
            max_samples=15000 if split == 'train' else 1000,
        )
        self.captions = self._generate_pseudo_captions()
        self._build_vocabulary()

    def _generate_pseudo_captions(self):
        captions = []
        for sample in self.dataset:
            label = sample['label']
            caption = f"A person is {label}."  # Simple pseudo-caption
            captions.append(caption)
        return captions

    def _build_vocabulary(self):
        all_words = []
        for caption in self.captions:
            words = word_tokenize(caption.lower())
            all_words.extend(words)
        unique_words = set(all_words)
        for word in unique_words:
            if word not in self.vocabulary:
                idx = len(self.vocabulary)
                self.vocabulary[word] = idx
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def _load_video_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = np.linspace(0, frame_count-1, self.max_frames, dtype=int)
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        cap.release()
        return frames

    def _load_audio_features(self, video_path):
        # Extract audio using librosa
        try:
            y, sr = librosa.load(video_path, sr=16000)  # VGGish expects 16kHz
            # Split audio into segments aligned with frames
            segment_length = len(y) // self.max_frames
            audio_features = []
            for i in range(self.max_frames):
                start = i * segment_length
                end = (i + 1) * segment_length
                segment = y[start:end]
                if len(segment) < 16000:  # Pad short segments
                    segment = np.pad(segment, (0, 16000 - len(segment)))
                # Compute VGGish features
                with torch.no_grad():
                    feature = self.vggish(torch.tensor(segment, dtype=torch.float32).unsqueeze(0))
                audio_features.append(feature.squeeze(0))
            return torch.stack(audio_features)  # [max_frames, 128]
        except Exception as e:
            print(f"Audio extraction failed for {video_path}: {e}")
            return torch.zeros(self.max_frames, 128)

    def _tokenize_caption(self, caption):
        tokens = word_tokenize(caption.lower())
        indices = [self.vocabulary['<SOS>']]
        for token in tokens:
            indices.append(self.vocabulary.get(token, self.vocabulary['<UNK>']))
        indices.append(self.vocabulary['<EOS>'])
        if len(indices) < self.max_caption_length:
            indices += [self.vocabulary['<PAD>']] * (self.max_caption_length - len(indices))
        else:
            indices = indices[:self.max_caption_length]
        return torch.tensor(indices, dtype=torch.long)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        video_path = sample.filepath
        caption = self.captions[idx]

        # Load video frames
        frames = self._load_video_frames(video_path)
        if self.transform:
            frames = [self.transform(frame) for frame in frames]
        frames = torch.stack(frames)  # [max_frames, C, H, W]

        # Load audio features
        audio_features = self._load_audio_features(video_path)  # [max_frames, 128]

        # Tokenize caption
        caption_tensor = self._tokenize_caption(caption)

        return frames, audio_features, caption_tensor

def get_data_loader(dataset_dir, split='train', batch_size=8):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = KineticsMultimodalDataset(dataset_dir, split, transform=transform)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'), num_workers=4)
    return data_loader, dataset.vocabulary