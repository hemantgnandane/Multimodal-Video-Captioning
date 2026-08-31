import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import numpy as np
import sys

def load_model():
    """Load the BLIP model and processor"""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return model, processor, device

def process_video(video_path, frame_interval=30):
    """Process video and generate captions for frames"""
    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Load model
    model, processor, device = load_model()
    
    captions = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process every nth frame
        if frame_count % frame_interval == 0:
            # Convert frame to PIL Image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb).convert('RGB')
            
            # Generate caption
            inputs = processor(images=[pil_image], return_tensors="pt").to(device)
            outputs = model.generate(**inputs, max_new_tokens=50)
            caption = processor.decode(outputs[0], skip_special_tokens=True)
            
            # Store caption with timestamp
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            captions.append({
                'timestamp': timestamp,
                'caption': caption
            })
            
            print(f"Timestamp: {timestamp:.2f}s, Caption: {caption}")
        
        frame_count += 1
    
    cap.release()
    return captions

def save_captions(captions, output_file="captions.txt"):
    """Save captions to a text file"""
    with open(output_file, 'w') as f:
        for item in captions:
            f.write(f"[{item['timestamp']:.2f}s]: {item['caption']}\n")

def main():
    if len(sys.argv) != 2:
        print("Usage: python video_captioning.py <video_path>")
        return
    
    video_path = sys.argv[1]
    captions = process_video(video_path, frame_interval=30)  # Process every 30th frame
    if captions:
        save_captions(captions)
        print(f"Captions saved to captions.txt")

if __name__ == "__main__":
    main()