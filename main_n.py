import os
import torch
from dataset import get_data_loader
from model import VideoCaptioningModel
from train import train_model
from evaluate import evaluate_model
from utils import preprocess_video, decode_caption
from torchvision import transforms
import argparse

def main():
    parser = argparse.ArgumentParser(description='Video Captioning Project')
    parser.add_argument('--dataset_dir', type=str, default='~/.mxnet/datasets/kinetics400_5per',
                        help='Path to Kinetics-400 5% dataset')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (cuda or cpu)')
    args = parser.parse_args()

    # Data preparation
    train_loader, vocab = get_data_loader(args.dataset_dir, split='train', batch_size=args.batch_size)
    val_loader, _ = get_data_loader(args.dataset_dir, split='val', batch_size=args.batch_size)
    test_loader, _ = get_data_loader(args.dataset_dir, split='test', batch_size=args.batch_size)

    # Model initialization
    model = VideoCaptioningModel(vocab_size=len(vocab), embed_size=256, hidden_size=512)
    
    # Training
    model = train_model(model, train_loader, val_loader, len(vocab), num_epochs=args.num_epochs, device=args.device)
    
    # Evaluation
    idx2word = {idx: word for word, idx in vocab.items()}
    evaluate_model(model, test_loader, idx2word, device=args.device)

    # Example inference
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Assume a sample video for inference
    sample_video = os.path.join(args.dataset_dir, 'test/sample_video.mp4')  # Replace with actual path
    if os.path.exists(sample_video):
        video_tensor = preprocess_video(sample_video, transform=transform).to(args.device)
        model.eval()
        with torch.no_grad():
            caption_indices = model.generate_caption(video_tensor)
        caption = decode_caption(caption_indices[0], idx2word)
        print(f"Generated Caption: {caption}")

if __name__ == '__main__':
    main()