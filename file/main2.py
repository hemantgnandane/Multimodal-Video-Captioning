import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration, WhisperProcessor, WhisperForConditionalGeneration
import numpy as np
import sys
import subprocess
from pydub import AudioSegment
import os
import tempfile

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
        print(f"Error: Could not extract audio from {video_path}. Ensure ffmpeg is installed.")
        return False

def transcribe_audio(audio_path, whisper_model, whisper_processor, device):
    """Transcribe audio with timestamps using Whisper"""
    # Load audio
    audio = AudioSegment.from_file(audio_path)
    sample_rate = audio.frame_rate
    audio_np = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0

    # Process audio in chunks (30-second segments for efficiency)
    chunk_duration_ms = 30000  # 30 seconds
    transcriptions = []

    for start_ms in range(0, len(audio), chunk_duration_ms):
        end_ms = min(start_ms + chunk_duration_ms, len(audio))
        chunk = audio[start_ms:end_ms]
        
        # Export chunk to temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            chunk.export(temp_file.name, format="wav")
            chunk_audio = AudioSegment.from_file(temp_file.name).get_array_of_samples()
            chunk_audio_np = np.array(chunk_audio, dtype=np.float32) / 32768.0

        # Transcribe chunk
        inputs = whisper_processor(chunk_audio_np, sampling_rate=sample_rate, return_tensors="pt").to(device)
        outputs = whisper_model.generate(**inputs, return_timestamps=True)
        transcription = whisper_processor.batch_decode(outputs, skip_special_tokens=True)[0]

        # Store transcription with timestamp
        start_time = start_ms / 1000.0
        transcriptions.append({
            'timestamp': start_time,
            'text': transcription.strip()
        })

        # Clean up temp file
        os.unlink(temp_file.name)

    return transcriptions

def combine_captions(vision_captions, audio_transcriptions):
    """Combine vision captions and audio transcriptions into unified captions"""
    combined_captions = []
    
    for v_caption in vision_captions:
        timestamp = v_caption['timestamp']
        visual_caption = v_caption['caption']
        
        # Find the closest audio transcription
        closest_audio = None
        min_time_diff = float('inf')
        
        for audio in audio_transcriptions:
            time_diff = abs(timestamp - audio['timestamp'])
            if time_diff < min_time_diff and audio['text']:
                min_time_diff = time_diff
                closest_audio = audio['text']
        
        # Combine captions
        if closest_audio and min_time_diff < 5.0:  # Consider audio within 5 seconds
            combined_text = f"{visual_caption}. Audio context: {closest_audio}"
        else:
            combined_text = visual_caption
        
        combined_captions.append({
            'timestamp': timestamp,
            'caption': combined_text
        })
    
    return combined_captions

def process_video(video_path, frame_interval=30):
    """Process video for visual captions and audio transcriptions"""
    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None, None
    
    # Load models
    vision_model, vision_processor, vision_device = load_vision_model()
    whisper_model, whisper_processor, whisper_device = load_audio_model()
    
    # Extract audio
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
        temp_audio_path = temp_audio.name
    
    if not extract_audio(video_path, temp_audio_path):
        cap.release()
        return None, None
    
    # Transcribe audio
    audio_transcriptions = transcribe_audio(temp_audio_path, whisper_model, whisper_processor, whisper_device)
    os.unlink(temp_audio_path)  # Clean up audio file
    
    # Process video frames
    vision_captions = []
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
            
            # Generate visual caption
            inputs = vision_processor(images=[pil_image], return_tensors="pt").to(vision_device)
            outputs = vision_model.generate(**inputs, max_new_tokens=50)
            caption = vision_processor.decode(outputs[0], skip_special_tokens=True)
            
            # Store caption with timestamp
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            vision_captions.append({
                'timestamp': timestamp,
                'caption': caption
            })
            
            print(f"Timestamp: {timestamp:.2f}s, Visual Caption: {caption}")
        
        frame_count += 1
    
    cap.release()
    
    # Combine vision and audio captions
    combined_captions = combine_captions(vision_captions, audio_transcriptions)
    
    return combined_captions, audio_transcriptions

def save_captions(captions, output_file="captions_with_audio.txt"):
    """Save combined captions to a text file"""
    with open(output_file, 'w') as f:
        for item in captions:
            f.write(f"[{item['timestamp']:.2f}s]: {item['caption']}\n")

def main():
    if len(sys.argv) != 2:
        print("Usage: python video_captioning_with_audio.py <video_path>")
        return
    
    video_path = sys.argv[1]
    captions, audio_transcriptions = process_video(video_path, frame_interval=30)
    if captions:
        save_captions(captions)
        print(f"Combined captions saved to captions_with_audio.txt")
        print("Audio transcriptions:")
        for audio in audio_transcriptions:
            if audio['text']:
                print(f"[{audio['timestamp']:.2f}s]: {audio['text']}")

if __name__ == "__main__":
    main()