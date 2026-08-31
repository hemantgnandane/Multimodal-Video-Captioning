import torch
import torch.nn as nn
import torchvision.models as models

class MultimodalVideoCaptioningModel(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, max_frames=16):
        super(MultimodalVideoCaptioningModel, self).__init__()
        self.max_frames = max_frames

        # Video Encoder: ResNet-50
        resnet = models.resnet50(weights='DEFAULT')
        self.encoder_cnn = nn.Sequential(*list(resnet.children())[:-1])
        self.encoder_fc = nn.Linear(resnet.fc.in_features, hidden_size)

        # Audio Encoder: Linear layer to project VGGish features
        self.audio_fc = nn.Linear(128, hidden_size)

        # Decoder: LSTM
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.decoder_lstm = nn.LSTM(embed_size + hidden_size * 2, hidden_size, batch_first=True)
        self.decoder_fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, frames, audio_features=None, captions=None, teacher_forcing_ratio=0.5):
        batch_size = frames.size(0)
        device = frames.device

        # Encode video frames
        video_features = []
        for t in range(self.max_frames):
            frame = frames[:, t]
            with torch.no_grad():
                feature = self.encoder_cnn(frame)
            feature = feature.view(batch_size, -1)
            feature = self.encoder_fc(feature)
            video_features.append(feature)
        video_features = torch.stack(video_features, dim=1).mean(dim=1)  # [batch_size, hidden_size]

        # Encode audio features
        if audio_features is not None:
            audio_feat = self.audio_fc(audio_features).mean(dim=1)  # [batch_size, hidden_size]
            combined_features = video_features + audio_feat
        else:
            combined_features = video_features

        # Decode
        outputs = []
        hidden = (torch.zeros(1, batch_size, hidden_size).to(device),
                  torch.zeros(1, batch_size, hidden_size).to(device))
        input_token = torch.full((batch_size, 1), 1, dtype=torch.long).to(device)  # <SOS>
        input_embed = self.embedding(input_token).squeeze(1)

        for t in range(captions.size(1) if captions is not None else 10):
            lstm_input = torch.cat([input_embed, combined_features], dim=1)
            lstm_input = lstm_input.unsqueeze(1)
            output, hidden = self.decoder_lstm(lstm_input, hidden)
            output = self.decoder_fc(output.squeeze(1))
            outputs.append(output)
            if captions is not None and torch.rand(1).item() < teacher_forcing_ratio:
                input_token = captions[:, t].unsqueeze(1)
            else:
                input_token = output.argmax(dim=1).unsqueeze(1)
            input_embed = self.embedding(input_token).squeeze(1)

        outputs = torch.stack(outputs, dim=1)
        return outputs

    def generate_caption(self, frames, audio_features=None, max_len=10):
        batch_size = frames.size(0)
        device = frames.device

        # Encode video
        video_features = []
        for t in range(self.max_frames):
            frame = frames[:, t]
            with torch.no_grad():
                feature = self.encoder_cnn(frame)
            feature = feature.view(batch_size, -1)
            feature = self.encoder_fc(feature)
            video_features.append(feature)
        video_features = torch.stack(video_features, dim=1).mean(dim=1)

        # Encode audio
        if audio_features is not None:
            audio_feat = self.audio_fc(audio_features).mean(dim=1)
            combined_features = video_features + audio_feat
        else:
            combined_features = video_features

        # Decode
        captions = []
        hidden = (torch.zeros(1, batch_size, hidden_size).to(device),
                  torch.zeros(1, batch_size, hidden_size).to(device))
        input_token = torch.full((batch_size, 1), 1, dtype=torch.long).to(device)
        input_embed = self.embedding(input_token).squeeze(1)

        for _ in range(max_len):
            lstm_input = torch.cat([input_embed, combined_features], dim=1)
            lstm_input = lstm_input.unsqueeze(1)
            output, hidden = self.decoder_lstm(lstm_input, hidden)
            output = self.decoder_fc(output.squeeze(1))
            predicted = output.argmax(dim=1)
            captions.append(predicted)
            input_embed = self.embedding(predicted.unsqueeze(1)).squeeze(1)

        captions = torch.stack(captions, dim=1)
        return captions

# Backward-compatible alias
VideoCaptioningModel = MultimodalVideoCaptioningModel