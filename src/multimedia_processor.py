"""
Multimedia Input Processor for Real-Time Translation and Summarization
Supports PDF, TXT, WORD, VIDEO, and AUDIO file formats
"""

import os
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import mimetypes

# Text processing
import PyPDF2
from docx import Document
import pandas as pd

# Audio/Video processing
import librosa
import speech_recognition as sr
import whisper
from moviepy import VideoFileClip
import cv2
import numpy as np

# File handling
try:
    import magic
    MAGIC_AVAILABLE = True
except ImportError:
    MAGIC_AVAILABLE = False
    magic = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultimediaProcessor:
    """Process various multimedia formats and extract text content."""
    
    def __init__(self):
        self.supported_formats = {
            'text': ['.txt', '.csv'],
            'pdf': ['.pdf'],
            'word': ['.docx', '.doc'],
            'audio': ['.wav', '.mp3', '.m4a', '.flac', '.ogg'],
            'video': ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        }
        
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        
        # Initialize Whisper model for better audio transcription
        self.whisper_model = None
        
    def get_file_type(self, file_path: str) -> str:
        """Determine file type using both extension and MIME type."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        # Check by extension first
        for file_type, extensions in self.supported_formats.items():
            if extension in extensions:
                return file_type
        
        # Fallback to MIME type detection
        if MAGIC_AVAILABLE:
            try:
                mime_type = magic.from_file(str(file_path), mime=True)
                if 'text' in mime_type:
                    return 'text'
                elif 'pdf' in mime_type:
                    return 'pdf'
                elif 'audio' in mime_type:
                    return 'audio'
                elif 'video' in mime_type:
                    return 'video'
                elif 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' in mime_type:
                    return 'word'
            except Exception as e:
                logger.warning(f"Could not determine MIME type for {file_path}: {e}")
        else:
            logger.warning("python-magic not available, using extension-based detection only")
        
        return 'unknown'
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {e}")
            return ""
    
    def extract_text_from_word(self, file_path: str) -> str:
        """Extract text from Word document."""
        try:
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from Word document {file_path}: {e}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        return file.read().strip()
                except UnicodeDecodeError:
                    continue
            logger.error(f"Could not decode text file {file_path}")
            return ""
        except Exception as e:
            logger.error(f"Error reading text file {file_path}: {e}")
            return ""
    
    def extract_text_from_csv(self, file_path: str) -> str:
        """Extract text from CSV file."""
        try:
            df = pd.read_csv(file_path)
            # Combine all text columns
            text_columns = df.select_dtypes(include=['object']).columns
            text = " ".join(df[text_columns].astype(str).agg(' '.join, axis=1))
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from CSV {file_path}: {e}")
            return ""
    
    def extract_audio_from_video(self, video_path: str, output_audio_path: str) -> str:
        """Extract audio from video file."""
        try:
            video = VideoFileClip(video_path)
            audio = video.audio
            audio.write_audiofile(output_audio_path, verbose=False, logger=None)
            audio.close()
            video.close()
            return output_audio_path
        except Exception as e:
            logger.error(f"Error extracting audio from video {video_path}: {e}")
            return ""
    
    def transcribe_audio_whisper(self, audio_path: str) -> str:
        """Transcribe audio using Whisper model."""
        try:
            if self.whisper_model is None:
                self.whisper_model = whisper.load_model("base")
            
            result = self.whisper_model.transcribe(audio_path)
            return result["text"].strip()
        except Exception as e:
            logger.error(f"Error transcribing audio with Whisper {audio_path}: {e}")
            return ""
    
    def transcribe_audio_sr(self, audio_path: str) -> str:
        """Transcribe audio using speech_recognition library."""
        try:
            with sr.AudioFile(audio_path) as source:
                audio = self.recognizer.record(source)
            
            # Try multiple recognition services
            for recognizer_method in [
                self.recognizer.recognize_google,
                self.recognizer.recognize_sphinx
            ]:
                try:
                    text = recognizer_method(audio)
                    return text.strip()
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    logger.warning(f"Recognition service error: {e}")
                    continue
            
            return ""
        except Exception as e:
            logger.error(f"Error transcribing audio with speech_recognition {audio_path}: {e}")
            return ""
    
    def extract_text_from_audio(self, audio_path: str) -> str:
        """Extract text from audio file using multiple methods."""
        # Try Whisper first (more accurate)
        text = self.transcribe_audio_whisper(audio_path)
        if text:
            return text
        
        # Fallback to speech_recognition
        text = self.transcribe_audio_sr(audio_path)
        return text
    
    def extract_text_from_video(self, video_path: str) -> Tuple[str, str]:
        """Extract text from video file (both audio transcription and OCR)."""
        # Extract audio and transcribe
        temp_audio_path = f"temp_audio_{os.getpid()}.wav"
        audio_path = self.extract_audio_from_video(video_path, temp_audio_path)
        
        audio_text = ""
        if audio_path and os.path.exists(audio_path):
            audio_text = self.extract_text_from_audio(audio_path)
            # Clean up temporary audio file
            try:
                os.remove(temp_audio_path)
            except:
                pass
        
        # TODO: Add OCR for video frames (optional enhancement)
        # This would require additional processing of video frames
        ocr_text = ""
        
        return audio_text, ocr_text
    
    def process_file(self, file_path: str) -> Dict[str, str]:
        """Process a single file and extract text content."""
        file_path = str(file_path)
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return {"error": "File not found", "text": "", "file_type": "unknown"}
        
        file_type = self.get_file_type(file_path)
        logger.info(f"Processing {file_type} file: {file_path}")
        
        result = {
            "file_path": file_path,
            "file_type": file_type,
            "text": "",
            "metadata": {}
        }
        
        try:
            if file_type == "pdf":
                result["text"] = self.extract_text_from_pdf(file_path)
            elif file_type == "word":
                result["text"] = self.extract_text_from_word(file_path)
            elif file_type == "text":
                if file_path.endswith('.csv'):
                    result["text"] = self.extract_text_from_csv(file_path)
                else:
                    result["text"] = self.extract_text_from_txt(file_path)
            elif file_type == "audio":
                result["text"] = self.extract_text_from_audio(file_path)
            elif file_type == "video":
                audio_text, ocr_text = self.extract_text_from_video(file_path)
                result["text"] = audio_text
                result["metadata"]["ocr_text"] = ocr_text
            else:
                result["error"] = f"Unsupported file type: {file_type}"
                logger.warning(f"Unsupported file type: {file_type}")
        
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Error processing file {file_path}: {e}")
        
        return result
    
    def process_multiple_files(self, file_paths: List[str]) -> List[Dict[str, str]]:
        """Process multiple files and return results."""
        results = []
        for file_path in file_paths:
            result = self.process_file(file_path)
            results.append(result)
        return results
    
    def get_supported_formats(self) -> Dict[str, List[str]]:
        """Get list of supported file formats."""
        return self.supported_formats.copy()

# Example usage and testing
if __name__ == "__main__":
    processor = MultimediaProcessor()
    
    # Test with sample files
    test_files = [
        "sample.txt",
        "sample.pdf", 
        "sample.docx",
        "sample.mp3",
        "sample.mp4"
    ]
    
    for file_path in test_files:
        if os.path.exists(file_path):
            result = processor.process_file(file_path)
            print(f"\nFile: {file_path}")
            print(f"Type: {result['file_type']}")
            print(f"Text length: {len(result['text'])}")
            print(f"Preview: {result['text'][:200]}...")
