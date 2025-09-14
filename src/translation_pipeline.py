"""
Real-Time Multilingual Translation and Summarization Pipeline
Uses state-of-the-art transformer models for translation and summarization
"""

import torch
import logging
from typing import List, Dict, Optional, Tuple
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    MarianMTModel, 
    MarianTokenizer,
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    pipeline
)
import gc
from .data_utils import detect_language, chunk_text_multilingual

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultilingualTranslationPipeline:
    """Real-time translation and summarization using multilingual transformers."""
    
    def __init__(self, device: str = "auto"):
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Initialize models
        self.translation_models = {}
        self.summarization_models = {}
        self.tokenizers = {}
        
        # Supported languages
        self.supported_languages = {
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
        
        # Model configurations
        self.model_configs = {
            'translation': {
                'marian': {
                    'model_name': 'Helsinki-NLP/opus-mt-en-{target}',
                    'supports': ['es', 'fr', 'de', 'it', 'pt', 'ru', 'zh', 'ja', 'ko', 'ar', 'hi']
                },
                'mbart': {
                    'model_name': 'facebook/mbart-large-50-many-to-many-mmt',
                    'supports': ['en', 'es', 'fr', 'de', 'it', 'pt', 'ru', 'zh', 'ja', 'ko', 'ar', 'hi']
                }
            },
            'summarization': {
                'mbart': {
                    'model_name': 'facebook/mbart-large-50-many-to-many-mmt',
                    'supports': ['en', 'es', 'fr', 'de', 'it', 'pt', 'ru', 'zh', 'ja', 'ko', 'ar', 'hi']
                },
                'mt5': {
                    'model_name': 'google/mt5-base',
                    'supports': ['en', 'es', 'fr', 'de', 'it', 'pt', 'ru', 'zh', 'ja', 'ko', 'ar', 'hi']
                }
            }
        }
        
        # Load default models
        self._load_default_models()
    
    def _load_default_models(self):
        """Load default translation and summarization models."""
        try:
            # Load only essential models to reduce download time and memory usage
            logger.info("Loading essential translation models...")
            
            # Load one high-quality model for English to Spanish (most common use case)
            self.translation_models['en_es'] = pipeline("translation", model="Helsinki-NLP/opus-mt-en-es")
            
            # Load a few other key languages
            self.translation_models['en_fr'] = pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
            self.translation_models['en_de'] = pipeline("translation", model="Helsinki-NLP/opus-mt-en-de")
            
            logger.info("Essential translation models loaded successfully!")
            logger.info("Note: Only 3 models loaded instead of 12 to save space and time")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            # Fallback to smaller models
            self._load_fallback_models()
    
    def _load_fallback_models(self):
        """Load smaller fallback models if main models fail."""
        try:
            logger.info("Loading fallback models...")
            # Use smaller models as fallback
            self.translation_models['marian_en_es'] = pipeline(
                "translation", 
                model="Helsinki-NLP/opus-mt-en-es",
                device=0 if self.device == "cuda" else -1
            )
            self.translation_models['marian_en_fr'] = pipeline(
                "translation", 
                model="Helsinki-NLP/opus-mt-en-fr",
                device=0 if self.device == "cuda" else -1
            )
            
            self.summarization_models['t5'] = pipeline(
                "summarization",
                model="t5-small",
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Fallback models loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading fallback models: {e}")
    
    def get_language_code(self, text: str) -> str:
        """Get language code for text."""
        detected = detect_language(text)
        return detected if detected in self.supported_languages else 'en'
    
    def translate_with_mbart(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text using mBART model."""
        try:
            if 'mbart' not in self.translation_models:
                return text
            
            tokenizer = self.tokenizers['mbart']
            model = self.translation_models['mbart']
            
            # Set source and target language
            tokenizer.src_lang = source_lang
            
            # Tokenize input
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate translation
            with torch.no_grad():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=tokenizer.lang_code_to_id.get(target_lang, tokenizer.lang_code_to_id['en_XX']),
                    max_length=512,
                    num_beams=4,
                    early_stopping=True
                )
            
            # Decode output
            translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            return translation
            
        except Exception as e:
            logger.error(f"Error in mBART translation: {e}")
            return text
    
    def translate_with_marian(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text using MarianMT models."""
        try:
            model_key = f'marian_{source_lang}_{target_lang}'
            if model_key in self.translation_models:
                result = self.translation_models[model_key](text)
                return result[0]['translation_text']
            else:
                # Try to load the model
                model_name = f'Helsinki-NLP/opus-mt-{source_lang}-{target_lang}'
                pipeline_model = pipeline(
                    "translation", 
                    model=model_name,
                    device=0 if self.device == "cuda" else -1
                )
                self.translation_models[model_key] = pipeline_model
                result = pipeline_model(text)
                return result[0]['translation_text']
                
        except Exception as e:
            logger.error(f"Error in MarianMT translation: {e}")
            return text
    
    def translate_text(self, text: str, source_lang: str = None, target_lang: str = 'en') -> Dict[str, str]:
        """Translate text from source language to target language."""
        if not text.strip():
            return {"translation": "", "source_language": source_lang or "unknown", "target_language": target_lang}
        
        # Auto-detect source language if not provided
        if source_lang is None:
            source_lang = self.get_language_code(text)
        
        # If source and target are the same, return original text
        if source_lang == target_lang:
            return {"translation": text, "source_language": source_lang, "target_language": target_lang}
        
        # Use available translation models
        translation = text
        
        # Try specific language pair model
        model_key = f"{source_lang}_{target_lang}"
        if model_key in self.translation_models:
            try:
                result = self.translation_models[model_key](text)
                translation = result[0]['translation_text']
            except Exception as e:
                logger.error(f"Error translating with {model_key}: {e}")
                translation = text
        else:
            # If no specific model available, return original text
            logger.warning(f"No translation model available for {source_lang} to {target_lang}")
            translation = text
        
        return {
            "translation": translation,
            "source_language": source_lang,
            "target_language": target_lang
        }
    
    def summarize_with_mt5(self, text: str, language: str = 'en') -> str:
        """Summarize text using MT5 model."""
        try:
            if 'mt5' not in self.summarization_models:
                return self._simple_summary(text)
            
            tokenizer = self.tokenizers['mt5']
            model = self.summarization_models['mt5']
            
            # Prepare input
            input_text = f"summarize: {text}"
            inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate summary
            with torch.no_grad():
                summary_ids = model.generate(
                    **inputs,
                    max_length=150,
                    min_length=30,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False
                )
            
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            # Clean up summary
            if '<extra_id_' in summary or summary.strip() == '':
                return self._simple_summary(text)
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in MT5 summarization: {e}")
            return self._simple_summary(text)
    
    def _simple_summary(self, text: str) -> str:
        """Create a simple extractive summary."""
        sentences = text.split('. ')
        if len(sentences) <= 2:
            return text
        
        # Take first 2 sentences as summary
        summary_sentences = sentences[:2]
        summary = '. '.join(summary_sentences)
        if not summary.endswith('.'):
            summary += '.'
        
        return summary
    
    def summarize_with_t5(self, text: str) -> str:
        """Summarize text using T5 model."""
        try:
            if 't5' in self.summarization_models:
                result = self.summarization_models['t5'](text, max_length=150, min_length=30)
                return result[0]['summary_text']
            else:
                return text[:200] + "..." if len(text) > 200 else text
                
        except Exception as e:
            logger.error(f"Error in T5 summarization: {e}")
            return text[:200] + "..." if len(text) > 200 else text
    
    def summarize_text(self, text: str, language: str = 'en') -> str:
        """Summarize text in the specified language."""
        if not text.strip():
            return ""
        
        # Try MT5 first (multilingual)
        if 'mt5' in self.summarization_models:
            summary = self.summarize_with_mt5(text, language)
        else:
            # Fallback to T5
            summary = self.summarize_with_t5(text)
        
        return summary
    
    def process_document(self, text: str, target_language: str = 'en', 
                        source_language: str = None, summarize: bool = True) -> Dict[str, str]:
        """Process a document: translate and optionally summarize."""
        if not text.strip():
            return {
                "original_text": text,
                "translation": "",
                "summary": "",
                "source_language": source_language or "unknown",
                "target_language": target_language
            }
        
        # Auto-detect source language
        if source_language is None:
            source_language = self.get_language_code(text)
        
        # Translate text
        translation_result = self.translate_text(text, source_language, target_language)
        translation = translation_result["translation"]
        
        # Summarize if requested
        summary = ""
        if summarize:
            summary = self.summarize_text(translation, target_language)
        
        return {
            "original_text": text,
            "translation": translation,
            "summary": summary,
            "source_language": source_language,
            "target_language": target_language
        }
    
    def process_multiple_documents(self, texts: List[str], target_language: str = 'en',
                                 source_language: str = None, summarize: bool = True) -> List[Dict[str, str]]:
        """Process multiple documents."""
        results = []
        for text in texts:
            result = self.process_document(text, target_language, source_language, summarize)
            results.append(result)
        return results
    
    def process_long_text(self, text: str, target_language: str = 'en', 
                         source_language: str = None, chunk_size: int = 500) -> Dict[str, str]:
        """Process long text by chunking and processing each chunk."""
        if not text.strip():
            return {
                "original_text": text,
                "translation": "",
                "summary": "",
                "source_language": source_language or "unknown",
                "target_language": target_language
            }
        
        # Chunk the text
        chunks = chunk_text_multilingual(text, chunk_size)
        
        # Process each chunk
        translated_chunks = []
        for chunk in chunks:
            translation_result = self.translate_text(chunk, source_language, target_language)
            translated_chunks.append(translation_result["translation"])
        
        # Combine translated chunks
        full_translation = " ".join(translated_chunks)
        
        # Summarize the full translation
        summary = self.summarize_text(full_translation, target_language)
        
        return {
            "original_text": text,
            "translation": full_translation,
            "summary": summary,
            "source_language": source_language or self.get_language_code(text),
            "target_language": target_language
        }
    
    def cleanup_memory(self):
        """Clean up GPU memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get list of supported languages."""
        return self.supported_languages.copy()

# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = MultilingualTranslationPipeline()
    
    # Test with sample text
    sample_text = "This is a sample text for translation and summarization testing."
    
    # Process document
    result = pipeline.process_document(
        text=sample_text,
        target_language='es',  # Spanish
        summarize=True
    )
    
    print("Original:", result['original_text'])
    print("Translation:", result['translation'])
    print("Summary:", result['summary'])
    print("Source Language:", result['source_language'])
    print("Target Language:", result['target_language'])
