import warnings
import os

# Suppress all warnings at the start
os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning,ignore::FutureWarning,ignore::UserWarning"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration, WhisperProcessor, WhisperForConditionalGeneration
import numpy as np
import sys
import subprocess
from pydub import AudioSegment
import tempfile
from collections import Counter
import re

def load_vision_model():
    """Load the BLIP model and processor for image captioning"""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return model, processor, device

def load_audio_model():
    """Load the Whisper model and processor for audio transcription"""
    processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return model, processor, device

def extract_audio(video_path, temp_audio_path):
    """Extract audio from video using ffmpeg"""
    try:
        subprocess.run([
            "ffmpeg", "-i", video_path, "-vn", "-acodec", "mp3", "-y", temp_audio_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False

def transcribe_audio(audio_path, whisper_model, whisper_processor, device):
    """Transcribe audio with timestamps using Whisper"""
    audio = AudioSegment.from_file(audio_path)
    target_sample_rate = 16000
    if audio.frame_rate != target_sample_rate:
        audio = audio.set_frame_rate(target_sample_rate)
    sample_rate = target_sample_rate
    audio_np = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0

    chunk_duration_ms = 30000
    transcriptions = []

    for start_ms in range(0, len(audio), chunk_duration_ms):
        end_ms = min(start_ms + chunk_duration_ms, len(audio))
        chunk = audio[start_ms:end_ms]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            chunk = chunk.set_frame_rate(target_sample_rate)
            chunk.export(temp_file.name, format="wav")
            chunk_audio = AudioSegment.from_file(temp_file.name).get_array_of_samples()
            chunk_audio_np = np.array(chunk_audio, dtype=np.float32) / 32768.0

        inputs = whisper_processor(chunk_audio_np, sampling_rate=sample_rate, return_tensors="pt").to(device)
        outputs = whisper_model.generate(**inputs, return_timestamps=True)
        transcription = whisper_processor.batch_decode(outputs, skip_special_tokens=True)[0]

        start_time = start_ms / 1000.0
        transcriptions.append({
            'timestamp': start_time,
            'text': transcription.strip()
        })

        os.unlink(temp_file.name)

    return transcriptions

def summarize_text(text_list, max_words=10):
    """Summarize a list of texts by extracting key phrases"""
    if not text_list:
        return ""
    
    combined_text = " ".join(text_list).lower()
    stop_words = {'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
    words = re.findall(r'\b\w+\b', combined_text)
    words = [w for w in words if w not in stop_words and len(w) > 2]
    
    word_counts = Counter(words)
    key_words = [word for word, _ in word_counts.most_common(5)]
    
    summary = []
    for text in text_list:
        for word in key_words:
            if word in text.lower() and text not in summary:
                summary.append(text)
                break
        if len(" ".join(summary).split()) >= max_words:
            break
    
    return " ".join(summary)[:max_words*5]

def combine_captions(vision_captions, audio_transcriptions):
    """Combine vision captions and audio transcriptions into unified captions"""
    timestamped_captions = []
    
    for v_caption in vision_captions:
        timestamp = v_caption['timestamp']
        visual_caption = v_caption['caption']
        
        closest_audio = None
        min_time_diff = float('inf')
        
        for audio in audio_transcriptions:
            time_diff = abs(timestamp - audio['timestamp'])
            if time_diff < min_time_diff and audio['text']:
                min_time_diff = time_diff
                closest_audio = audio['text']
        
        if closest_audio and min_time_diff < 5.0:
            combined_text = f"{visual_caption}. Audio context: {closest_audio}"
        else:
            combined_text = visual_caption
        
        timestamped_captions.append({
            'timestamp': timestamp,
            'caption': combined_text
        })
    
    # Count frequency of visual captions to identify dominant theme
    caption_counts = Counter([c['caption'] for c in vision_captions])
    total_captions = len(vision_captions)
    
    # Determine the dominant caption
    if caption_counts:
        dominant_caption, dominant_count = caption_counts.most_common(1)[0]
        dominant_ratio = dominant_count / total_captions
    else:
        dominant_caption, dominant_ratio = "No significant visual content", 0
    
    # Summarize visual content based on frequency
    visual_summary = ""
    if dominant_ratio > 0.5:
        visual_summary = dominant_caption
    else:
        significant_captions = [cap for cap, count in caption_counts.items() if count / total_captions >= 0.2]
        if significant_captions:
            visual_summary = " and ".join(significant_captions[:2])
        else:
            visual_summary = dominant_caption if dominant_caption != "No significant visual content" else "various scenes"
    
    # Summarize audio transcriptions
    audio_texts = [a['text'] for a in audio_transcriptions if a['text']]
    audio_summary = summarize_text(audio_texts, max_words=10)
    if not audio_summary:
        audio_summary = "no significant audio content detected"
    
    # Generate final combined caption
    final_caption = f"The video primarily shows {visual_summary}."
    if audio_summary != "no significant audio content detected":
        final_caption += f" The audio mentions {audio_summary}."
    
    return timestamped_captions, final_caption

def process_video(video_path, frame_interval=30):
    """Process video for visual captions and audio transcriptions"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None, None, None
    
    vision_model, vision_processor, vision_device = load_vision_model()
    whisper_model, whisper_processor, whisper_device = load_audio_model()
    
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
        temp_audio_path = temp_audio.name
    
    if not extract_audio(video_path, temp_audio_path):
        cap.release()
        return None, None, None
    
    audio_transcriptions = transcribe_audio(temp_audio_path, whisper_model, whisper_processor, whisper_device)
    os.unlink(temp_audio_path)
    
    vision_captions = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb).convert('RGB')
            
            inputs = vision_processor(images=[pil_image], return_tensors="pt").to(vision_device)
            outputs = vision_model.generate(**inputs, max_new_tokens=50)
            caption = vision_processor.decode(outputs[0], skip_special_tokens=True)
            
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            vision_captions.append({
                'timestamp': timestamp,
                'caption': caption
            })
            
            print(f"Timestamp: {timestamp:.2f}s, Visual Caption: {caption}")
        
        frame_count += 1
    
    cap.release()
    
    timestamped_captions, final_caption = combine_captions(vision_captions, audio_transcriptions)
    
    return timestamped_captions, audio_transcriptions, final_caption

def save_captions(timestamped_captions, final_caption, output_file="captions_with_audio.txt"):
    """Save timestamped captions and final combined caption to a text file"""
    with open(output_file, 'w') as f:
        for item in timestamped_captions:
            f.write(f"[{item['timestamp']:.2f}s]: {item['caption']}\n")
        f.write("\nFinal Combined Caption:\n")
        f.write(final_caption + "\n")

def save_audio_transcription(audio_transcriptions, output_file="audio_transcription.txt"):
    """Save concatenated audio transcription without timestamps"""
    audio_text = " ".join([audio['text'] for audio in audio_transcriptions if audio['text']])
    with open(output_file, 'w') as f:
        f.write("Audio Transcription:\n")
        f.write(audio_text + "\n")
    return audio_text

def main():
    if len(sys.argv) != 2:
        print("Usage: python video_captioning_with_audio.py <video_path>")
        return
    
    video_path = sys.argv[1]
    timestamped_captions, audio_transcriptions, final_caption = process_video(video_path, frame_interval=30)
    if timestamped_captions and final_caption:
        save_captions(timestamped_captions, final_caption)
        audio_text = save_audio_transcription(audio_transcriptions)
        print("\nFinal Combined Caption:")
        print(final_caption)
        print("\nAudio Transcription:")
        print(audio_text)

if __name__ == "__main__":
    main()