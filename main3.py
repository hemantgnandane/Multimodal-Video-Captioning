import cv2
import torch
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration, BlipProcessor, BlipForConditionalGeneration
import numpy as np
import sys
import warnings
from collections import Counter

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def load_model(use_blip2=True):
    """Load BLIP-2 or BLIP model and processor"""
    try:
        if use_blip2:
            processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
            model = Blip2ForConditionalGeneration.from_pretrained(
                "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16, device_map="auto"
            )
        else:
            processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    except Exception as e:
        print(f"Error loading BLIP-2: {e}. Falling back to BLIP.")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        use_blip2 = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not use_blip2:
        model = model.to(device)
    return model, processor, device

def compute_caption_similarity(caption1, caption2):
    """Compute simple word-overlap similarity between two captions"""
    words1 = set(caption1.lower().split())
    words2 = set(caption2.lower().split())
    common = words1.intersection(words2)
    return len(common) / max(len(words1), len(words2), 1)

def combine_captions(frame_captions):
    """Combine multiple frame captions into a single coherent caption"""
    if not frame_captions:
        return "No clear action detected"
    
    # Count frequency of captions
    caption_counts = Counter(frame_captions)
    most_common_caption = caption_counts.most_common(1)[0][0]
    
    # If there's low consensus, use similarity to find the best caption
    if caption_counts.most_common(1)[0][1] <= len(frame_captions) // 2:
        # Find caption with highest average similarity to others
        best_caption = max(
            frame_captions,
            key=lambda c: sum(compute_caption_similarity(c, other) for other in frame_captions) / len(frame_captions)
        )
        return best_caption
    
    return most_common_caption

def generate_summary(captions):
    """Generate a detailed narrative summary from per-second captions"""
    if not captions:
        return "No actions detected in the video."
    
    caption_texts = [item['caption'].lower() for item in captions]
    
    # Group captions by scene changes based on similarity
    grouped_captions = []
    current_group = [caption_texts[0]]
    for i in range(1, len(caption_texts)):
        if compute_caption_similarity(caption_texts[i-1], caption_texts[i]) > 0.5:
            current_group.append(caption_texts[i])
        else:
            grouped_captions.append(current_group)
            current_group = [caption_texts[i]]
    grouped_captions.append(current_group)
    
    # Summarize each group
    summary_parts = []
    for group in grouped_captions:
        if not group:
            continue
        # Extract key elements
        subjects = Counter()
        actions = Counter()
        locations = Counter()
        objects = Counter()
        
        for caption in group:
            words = caption.split()
            if "girl" in words:
                subjects["little girl"] += 1
            for action in ["standing", "sitting", "moving", "walking", "playing"]:
                if action in caption:
                    actions[action] += 1
            if "bathroom" in words:
                locations["bathroom"] += 1
            for obj in ["stool", "toilet", "dress"]:
                if obj in caption:
                    objects[obj] += 1
        
        subject = max(subjects, key=subjects.get, default="someone")
        action = max(actions, key=actions.get, default="engaged in activities")
        location = max(locations, key=locations.get, default="a place")
        obj = max(objects, key=objects.get, default=None)
        
        group_summary = f"{subject.capitalize()} is {action}"
        if obj:
            group_summary += f" involving a {obj}"
        group_summary += f" in {location}"
        if subjects[subject] > len(group) // 2:
            summary_parts.append(group_summary)
    
    # Build narrative
    if not summary_parts:
        return "The video shows various activities with no clear pattern."
    elif len(summary_parts) == 1:
        summary = f"{summary_parts[0]} for most of the video."
    else:
        summary = "The video shows "
        for i, part in enumerate(summary_parts):
            if i == len(summary_parts) - 1:
                summary += f"and later {part}."
            else:
                summary += f"{part}, "
    
    # Add unique events
    unique_captions = [c for c in caption_texts if caption_texts.count(c) == 1]
    if unique_captions:
        summary += f" There are brief moments where {unique_captions[0]}."
    
    return summary

def process_video(video_path):
    """Process video and generate captions for each second with multiple frames"""
    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    
    # Load model
    model, processor, device = load_model(use_blip2=True)
    
    captions = []
    fps = cap.get(cv2.CAP_PROP_FPS)  # Frames per second
    frame_interval = int(fps)  # Base interval for 1 second
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frames at each second with 5 frames (t-0.4s, t-0.2s, t, t+0.2s, t+0.4s)
        if frame_count % frame_interval == 0:
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frame_captions = []
            
            # Analyze 5 frames
            for offset in [-int(fps * 0.4), -int(fps * 0.2), 0, int(fps * 0.2), int(fps * 0.4)]:
                target_frame = frame_count + offset
                if 0 <= target_frame < total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ret, frame = cap.read()
                    if ret:
                        # Convert frame to PIL Image
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_image = Image.fromarray(frame_rgb).convert('RGB')
                        
                        # Generate caption
                        inputs = processor(images=[pil_image], return_tensors="pt").to(device)
                        outputs = model.generate(**inputs, max_new_tokens=50)
                        caption = processor.decode(outputs[0], skip_special_tokens=True)
                        frame_captions.append(caption)
                    
                    # Reset to current frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
            
            # Combine captions for this second
            combined_caption = combine_captions(frame_captions)
            
            captions.append({
                'timestamp': timestamp,
                'caption': combined_caption
            })
            
            print(f"Timestamp: {timestamp:.2f}s, Caption: {combined_caption}")
        
        frame_count += 1
    
    cap.release()
    return captions

def main():
    if len(sys.argv) != 2:
        print("Usage: python video_captioning.py <video_path>")
        return
    
    video_path = sys.argv[1]
    captions = process_video(video_path)
    if captions:
        summary = generate_summary(captions)
        print(f"\nThe video features: {summary}")

if __name__ == "__main__":
    main()