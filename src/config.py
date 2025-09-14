import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")
TEMP_DIR = os.path.join(BASE_DIR, "temp")

# Create directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# File paths
DOCS_FILE = os.path.join(DATA_DIR, "documents.csv")
SRT_FILE = os.path.join(OUTPUT_DIR, "captions.srt")

# Model configurations
MODEL_CONFIGS = {
    'translation': {
        'mbart': {
            'model_name': 'facebook/mbart-large-50-many-to-many-mmt',
            'max_length': 512,
            'num_beams': 4,
            'early_stopping': True
        },
        'marian': {
            'model_name': 'Helsinki-NLP/opus-mt-{src}-{tgt}',
            'max_length': 512,
            'num_beams': 4
        }
    },
    'summarization': {
        'mt5': {
            'model_name': 'google/mt5-base',
            'max_length': 150,
            'min_length': 30,
            'num_beams': 4,
            'early_stopping': True
        },
        't5': {
            'model_name': 't5-small',
            'max_length': 150,
            'min_length': 30
        }
    }
}

# Supported languages
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French', 
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ru': 'Russian',
    'zh': 'Chinese',
    'ja': 'Japanese',
    'ko': 'Korean',
    'ar': 'Arabic',
    'hi': 'Hindi'
}

# Supported file formats
SUPPORTED_FORMATS = {
    'text': ['.txt', '.csv'],
    'pdf': ['.pdf'],
    'word': ['.docx', '.doc'],
    'audio': ['.wav', '.mp3', '.m4a', '.flac', '.ogg'],
    'video': ['.mp4', '.avi', '.mov', '.mkv', '.webm']
}

# Processing settings
PROCESSING_CONFIG = {
    'chunk_size': 500,
    'chunk_overlap': 50,
    'max_file_size_mb': 100,
    'temp_audio_format': 'wav',
    'video_fps': 1,  # Frames per second for video processing
    'audio_sample_rate': 16000
}

# API settings
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'max_file_size': 100 * 1024 * 1024,  # 100MB
    'allowed_extensions': ['.txt', '.pdf', '.docx', '.mp3', '.wav', '.mp4', '.avi']
}

# Evaluation metrics
EVALUATION_CONFIG = {
    'rouge_metrics': ['rouge1', 'rouge2', 'rougeL'],
    'bleu_metrics': ['bleu'],
    'sacrebleu_metrics': ['sacrebleu']
}
