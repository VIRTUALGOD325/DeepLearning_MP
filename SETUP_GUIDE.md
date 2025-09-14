# 🚀 Setup Guide - Multilingual Translation & Summarization

## 📋 Overview

This project provides real-time multilingual translation and summarization for multiple file formats (PDF, TXT, WORD, VIDEO, AUDIO) using state-of-the-art AI models.

## 🎯 Quick Start Options


### Option 1: Streamlit GUI (Recommended)

```bash
# Install dependencies
pip install -r requirements.txt

# Run GUI
python gui.py
# OR on Windows
run_gui.bat
```

### Option 2: Command Line Interface

```bash
# Process single file
python main.py --input "document.pdf" --target-lang es --summarize

# Process multiple files
python main.py --input "file1.pdf" "file2.mp3" "file3.txt" --target-lang fr

# Interactive mode
python main.py --interactive
```

### Option 3: FastAPI Server

```bash
# Start API server
python api.py

# Access at http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Option 4: Create EXE (Windows)

```bash
# Build EXE
python build_exe.py
pyinstaller MultilingualTranslator.spec

# Or use batch file
build.bat
```

## 🛠️ Installation Steps

### 1. Prerequisites

- **Python 3.8+** (3.9+ recommended)
- **8GB+ RAM** (16GB recommended for large files)
- **5GB+ free disk space** (for AI models)
- **Internet connection** (for first-time model download)

### 2. Clone/Download Project

```bash
git clone <repository-url>
cd DL_NLP_MP
```

### 3. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Install additional dependencies for specific features
pip install bert-score  # For BERTScore evaluation
pip install nltk  # For NLTK features
```

### 4. Download AI Models (First Run)

The application will automatically download required models on first run:

- **mBART** (translation)
- **MT5** (summarization)
- **Whisper** (audio transcription)
- **MarianMT** (additional translation models)

## 🎮 Usage Guide

### Streamlit GUI

1. **Launch**: Run `python gui.py` or `run_gui.bat`
2. **Upload Files**: Drag & drop files or use file picker
3. **Select Language**: Choose target language from dropdown
4. **Configure Options**: Enable/disable summarization, evaluation
5. **Process**: Click "Process Files" button
6. **View Results**: See translations, summaries, and analytics
7. **Download**: Export results as text or CSV

### Command Line

```bash
# Basic usage
python main.py --input "document.pdf" --target-lang es

# With options
python main.py --input "file1.pdf" "file2.mp3" \
    --target-lang fr \
    --summarize \
    --evaluate \
    --output results.txt \
    --srt captions.srt

# Interactive mode
python main.py --interactive
```

### API Usage

```bash
# Start server
python api.py

# Test with curl
curl -X POST "http://localhost:8000/translate/text" \
    -H "Content-Type: application/json" \
    -d '{"text": "Hello world", "target_language": "es"}'

# Upload file
curl -X POST "http://localhost:8000/translate/file" \
    -F "file=@document.pdf" \
    -F "target_language=es" \
    -F "summarize=true"
```

## 📁 File Format Support

| Format    | Extensions                    | Description                    |
| --------- | ----------------------------- | ------------------------------ |
| **Text**  | .txt, .csv                    | Plain text files               |
| **PDF**   | .pdf                          | PDF documents                  |
| **Word**  | .docx, .doc                   | Microsoft Word documents       |
| **Audio** | .wav, .mp3, .m4a, .flac, .ogg | Audio files for transcription  |
| **Video** | .mp4, .avi, .mov, .mkv, .webm | Video files (audio extraction) |

## 🌍 Supported Languages

| Code | Language | Code | Language   |
| ---- | -------- | ---- | ---------- |
| en   | English  | es   | Spanish    |
| fr   | French   | de   | German     |
| it   | Italian  | pt   | Portuguese |
| ru   | Russian  | zh   | Chinese    |
| ja   | Japanese | ko   | Korean     |
| ar   | Arabic   | hi   | Hindi      |

## ⚙️ Configuration

### Environment Variables

```bash
# Optional: Set model cache directory
export TRANSFORMERS_CACHE=/path/to/cache

# Optional: Set CUDA device
export CUDA_VISIBLE_DEVICES=0
```

### Configuration File

Edit `src/config.py` to modify:

- Supported languages
- File format support
- Processing parameters
- Model configurations

## 🔧 Troubleshooting

### Common Issues

#### 1. Out of Memory Error

```bash
# Reduce batch size in config.py
PROCESSING_CONFIG['chunk_size'] = 250

# Use CPU instead of GPU
export CUDA_VISIBLE_DEVICES=""
```

#### 2. Model Download Fails

```bash
# Manual model download
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/mbart-large-50-many-to-many-mmt')"
```

#### 3. Audio/Video Processing Issues

```bash
# Install FFmpeg
# Windows: Download from https://ffmpeg.org/
# macOS: brew install ffmpeg
# Linux: sudo apt install ffmpeg
```

#### 4. Slow Performance

- Close other applications
- Use smaller chunk sizes
- Process files individually
- Ensure sufficient RAM

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
python gui.py
```

## 📊 Performance Tips

### For Large Files

1. **Chunk Processing**: Large files are automatically chunked
2. **Memory Management**: Models are cached to reduce memory usage
3. **Batch Processing**: Process multiple small files together

### For Better Accuracy

1. **Clean Audio**: Use high-quality audio files
2. **Clear Text**: Ensure good text quality in documents
3. **Appropriate Language**: Select correct source language

## 🚀 Advanced Usage

### Custom Models

```python
# Use custom translation model
from src.translation_pipeline import MultilingualTranslationPipeline
pipeline = MultilingualTranslationPipeline()
pipeline.translation_models['custom'] = your_model
```

### Batch Processing

```python
# Process multiple files programmatically
from src.data_utils import process_multimedia_input
from src.translation_pipeline import MultilingualTranslationPipeline

files = ['file1.pdf', 'file2.mp3', 'file3.txt']
pipeline = MultilingualTranslationPipeline()

for file in files:
    df = process_multimedia_input(file)
    # Process each file...
```

### API Integration

```python
# Use as a library
from src.translation_pipeline import MultilingualTranslationPipeline

pipeline = MultilingualTranslationPipeline()
result = pipeline.process_document(
    text="Your text here",
    target_language="es",
    summarize=True
)
```

## 📈 Evaluation

### Available Metrics

- **ROUGE**: For summarization quality
- **BLEU**: For translation quality
- **METEOR**: For semantic similarity
- **BERTScore**: For semantic evaluation

### Running Evaluation

```bash
# Enable evaluation
python main.py --input "test.pdf" --evaluate

# Or use evaluation module directly
python -c "from src.evaluation import EvaluationMetrics; print('Evaluation ready')"
```

## 🔒 Security & Privacy

- **Local Processing**: All processing happens on your machine
- **No Data Upload**: Files are not sent to external servers
- **Temporary Files**: Temporary files are automatically cleaned up
- **Memory Only**: Sensitive data is not permanently stored

## 📞 Support

### Getting Help

1. Check this setup guide
2. Review error messages in console
3. Check system requirements
4. Try with smaller files first

### System Requirements

- **OS**: Windows 10+, macOS 10.14+, Ubuntu 18.04+
- **Python**: 3.8+ (3.9+ recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 5GB+ free space
- **Internet**: Required for initial model download

---

**🎉 You're all set! Choose your preferred method and start translating!**
