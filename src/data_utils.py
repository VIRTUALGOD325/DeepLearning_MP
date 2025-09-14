import pandas as pd
import re
import os
from typing import List, Dict, Union
from .multimedia_processor import MultimediaProcessor

def load_documents(file_path: str) -> pd.DataFrame:
    """Load documents from CSV with column 'document_text'."""
    return pd.read_csv(file_path)

def clean_text(text: str) -> str:
    """Enhanced text cleaning: preserve multilingual characters."""
    if not text or pd.isna(text):
        return ""
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove special characters but preserve multilingual text
    text = re.sub(r'[^\w\s\u00C0-\u017F\u0100-\u024F\u1E00-\u1EFF\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F\u1C80-\u1C88\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF\u4E00-\u9FFF\u3400-\u4DBF\u20000-\u2A6DF\u2A700-\u2B73F\u2B740-\u2B81F\u2B820-\u2CEAF\uF900-\uFAFF\u2F800-\u2FA1F\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3200-\u32FF\u3300-\u33FF\u3400-\u4DBF\u4DC0-\u4DFF\u4E00-\u9FFF\uF900-\uFAFF\u2F800-\u2FA1F\u2E80-\u2EFF\u2F00-\u2FDF\u31C0-\u31EF\u3200-\u32FF\u3300-\u33FF\uFE30-\uFE4F\uF900-\uFAFF\u2F800-\u2FA1F\u2E80-\u2EFF\u2F00-\u2FDF\u31C0-\u31EF\u3200-\u32FF\u3300-\u33FF\uFE30-\uFE4F]', ' ', text)
    
    return text.strip()

def preprocess_documents(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text cleaning to dataframe."""
    df["clean_text"] = df["document_text"].apply(clean_text)
    return df

def process_multimedia_input(file_paths: Union[str, List[str]]) -> pd.DataFrame:
    """Process multimedia files and return a DataFrame with extracted text."""
    processor = MultimediaProcessor()
    
    if isinstance(file_paths, str):
        file_paths = [file_paths]
    
    results = processor.process_multiple_files(file_paths)
    
    # Convert to DataFrame
    data = []
    for result in results:
        if result.get("text") and not result.get("error"):
            data.append({
                "file_path": result["file_path"],
                "file_type": result["file_type"],
                "document_text": result["text"],
                "metadata": result.get("metadata", {})
            })
    
    df = pd.DataFrame(data)
    if not df.empty:
        df["clean_text"] = df["document_text"].apply(clean_text)
    
    return df

def detect_language(text: str) -> str:
    """Simple language detection based on character patterns."""
    if not text:
        return "unknown"
    
    # Count different character types
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    cyrillic_chars = len(re.findall(r'[\u0400-\u04FF]', text))
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    chinese_chars = len(re.findall(r'[\u4E00-\u9FFF]', text))
    japanese_chars = len(re.findall(r'[\u3040-\u309F\u30A0-\u30FF]', text))
    korean_chars = len(re.findall(r'[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]', text))
    
    total_chars = len(re.findall(r'[a-zA-Z\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]', text))
    
    if total_chars == 0:
        return "unknown"
    
    # Determine dominant script
    char_counts = {
        'en': latin_chars,
        'ru': cyrillic_chars,
        'ar': arabic_chars,
        'zh': chinese_chars,
        'ja': japanese_chars,
        'ko': korean_chars
    }
    
    dominant_lang = max(char_counts, key=char_counts.get)
    if char_counts[dominant_lang] / total_chars > 0.5:
        return dominant_lang
    
    return "unknown"

def chunk_text_multilingual(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Chunk text while preserving sentence boundaries for multilingual content."""
    if not text:
        return []
    
    # Split by sentences (more sophisticated for multilingual)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= chunk_size:
            current_chunk += sentence + ". "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + ". "
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def save_as_srt(texts, filepath):
    """Export sentences as captions (SRT format)."""
    with open(filepath, "w", encoding="utf-8") as f:
        for i, sentence in enumerate(texts, 1):
            f.write(f"{i}\n00:00:{i:02},000 --> 00:00:{i+1:02},000\n{sentence}\n\n")

def save_translation_results(results: List[Dict], output_file: str):
    """Save translation and summarization results to file."""
    with open(output_file, "w", encoding="utf-8") as f:
        for i, result in enumerate(results, 1):
            f.write(f"=== Document {i} ===\n")
            f.write(f"File: {result.get('file_path', 'Unknown')}\n")
            f.write(f"Original Language: {result.get('source_language', 'Unknown')}\n")
            f.write(f"Target Language: {result.get('target_language', 'Unknown')}\n\n")
            
            f.write("Original Text:\n")
            f.write(f"{result.get('original_text', '')}\n\n")
            
            f.write("Translation:\n")
            f.write(f"{result.get('translation', '')}\n\n")
            
            f.write("Summary:\n")
            f.write(f"{result.get('summary', '')}\n\n")
            
            f.write("-" * 50 + "\n\n")
