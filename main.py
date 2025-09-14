import argparse
import os
import time
import logging
from typing import List, Dict, Union
import pandas as pd
from pathlib import Path

from src import config
from src.data_utils import (
    load_documents, 
    preprocess_documents, 
    process_multimedia_input,
    save_as_srt,
    save_translation_results,
    detect_language
)
from src.nlp_utils import split_sentences, named_entities, chunk_text
from src.translation_pipeline import MultilingualTranslationPipeline
from src.evaluation import EvaluationMetrics

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def process_single_file(file_path: str, target_language: str = 'en', 
                       summarize: bool = True, evaluate: bool = False) -> Dict:
    """Process a single file for translation and summarization."""
    logger.info(f"Processing file: {file_path}")
    
    # Initialize pipeline
    pipeline = MultilingualTranslationPipeline()
    
    # Process multimedia input
    df = process_multimedia_input(file_path)
    
    if df.empty:
        logger.error(f"No text extracted from {file_path}")
        return {"error": "No text extracted", "file_path": file_path}
    
    results = []
    evaluation_results = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        if not text.strip():
            continue
        
        # Detect source language
        source_language = detect_language(text)
        
        # Process document
        start_time = time.time()
        result = pipeline.process_document(
            text=text,
            target_language=target_language,
            source_language=source_language,
            summarize=summarize
        )
        processing_time = time.time() - start_time
        
        # Add metadata
        result.update({
            'file_path': file_path,
            'file_type': row['file_type'],
            'processing_time': processing_time,
            'text_length': len(text)
        })
        
        results.append(result)
        
        # Evaluate if requested
        if evaluate:
            evaluator = EvaluationMetrics()
            # For evaluation, we would need reference translations/summaries
            # This is a placeholder for future implementation
            eval_result = {
                'file_path': file_path,
                'source_language': source_language,
                'target_language': target_language,
                'evaluation_available': False
            }
            evaluation_results.append(eval_result)
    
    return {
        'results': results,
        'evaluation': evaluation_results,
        'total_files': 1,
        'total_documents': len(results)
    }

def process_multiple_files(file_paths: List[str], target_language: str = 'en',
                          summarize: bool = True, evaluate: bool = False) -> Dict:
    """Process multiple files for translation and summarization."""
    logger.info(f"Processing {len(file_paths)} files")
    
    all_results = []
    all_evaluations = []
    total_processing_time = 0
    
    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}")
            continue
        
        start_time = time.time()
        result = process_single_file(file_path, target_language, summarize, evaluate)
        processing_time = time.time() - start_time
        total_processing_time += processing_time
        
        if 'error' not in result:
            all_results.extend(result['results'])
            all_evaluations.extend(result['evaluation'])
    
    return {
        'results': all_results,
        'evaluation': all_evaluations,
        'total_files': len(file_paths),
        'total_documents': len(all_results),
        'total_processing_time': total_processing_time
    }

def main(input_files: Union[str, List[str]], target_language: str = 'en',
         summarize: bool = True, evaluate: bool = False, 
         output_file: str = None, srt_file: str = None):
    """Main processing function."""
    
    # Convert single file to list
    if isinstance(input_files, str):
        input_files = [input_files]
    
    # Validate input files
    valid_files = []
    for file_path in input_files:
        if os.path.exists(file_path):
            valid_files.append(file_path)
        else:
            logger.warning(f"File not found: {file_path}")
    
    if not valid_files:
        logger.error("No valid input files found")
        return
    
    logger.info(f"Processing {len(valid_files)} files")
    logger.info(f"Target language: {target_language}")
    logger.info(f"Summarization: {summarize}")
    logger.info(f"Evaluation: {evaluate}")
    
    # Process files
    start_time = time.time()
    results = process_multiple_files(valid_files, target_language, summarize, evaluate)
    total_time = time.time() - start_time
    
    # Print summary
    print("\n" + "="*60)
    print("PROCESSING SUMMARY")
    print("="*60)
    print(f"Files processed: {results['total_files']}")
    print(f"Documents processed: {results['total_documents']}")
    print(f"Total processing time: {total_time:.2f} seconds")
    print(f"Average time per document: {total_time/max(results['total_documents'], 1):.2f} seconds")
    
    # Print sample results
    if results['results']:
        print("\n=== SAMPLE RESULTS ===")
        for i, result in enumerate(results['results'][:3]):  # Show first 3 results
            print(f"\nDocument {i+1}:")
            print(f"File: {result['file_path']}")
            print(f"Source Language: {result['source_language']}")
            print(f"Target Language: {result['target_language']}")
            print(f"Original Text: {result['original_text'][:100]}...")
            print(f"Translation: {result['translation'][:100]}...")
            if result['summary']:
                print(f"Summary: {result['summary'][:100]}...")
            print(f"Processing Time: {result['processing_time']:.2f}s")
    
    # Save results
    if output_file:
        save_translation_results(results['results'], output_file)
        logger.info(f"Results saved to {output_file}")
    
    # Save SRT captions
    if srt_file and results['results']:
        all_sentences = []
        for result in results['results']:
            sentences = split_sentences(result['translation'])
            all_sentences.extend(sentences)
        save_as_srt(all_sentences, srt_file)
        logger.info(f"Captions saved to {srt_file}")
    
    # Print evaluation results if available
    if evaluate and results['evaluation']:
        print("\n=== EVALUATION RESULTS ===")
        for eval_result in results['evaluation']:
            print(f"File: {eval_result['file_path']}")
            print(f"Evaluation available: {eval_result['evaluation_available']}")

def interactive_mode():
    """Interactive mode for real-time processing."""
    print("\n" + "="*60)
    print("REAL-TIME MULTILINGUAL TRANSLATION & SUMMARIZATION")
    print("="*60)
    print("Supported formats: PDF, TXT, WORD, VIDEO, AUDIO")
    print("Supported languages: en, es, fr, de, it, pt, ru, zh, ja, ko, ar, hi")
    print("Type 'quit' to exit")
    print("="*60)
    
    # Initialize pipeline
    pipeline = MultilingualTranslationPipeline()
    
    while True:
        try:
            # Get input file
            file_path = input("\nEnter file path (or 'quit'): ").strip()
            if file_path.lower() == 'quit':
                break
            
            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                continue
            
            # Get target language
            target_lang = input("Enter target language (default: en): ").strip() or 'en'
            if target_lang not in config.SUPPORTED_LANGUAGES:
                print(f"Unsupported language: {target_lang}")
                continue
            
            # Get summarization preference
            summarize_input = input("Generate summary? (y/n, default: y): ").strip().lower()
            summarize = summarize_input != 'n'
            
            # Process file
            print(f"\nProcessing {file_path}...")
            result = process_single_file(file_path, target_lang, summarize)
            
            if 'error' in result:
                print(f"Error: {result['error']}")
                continue
            
            # Display results
            for i, doc_result in enumerate(result['results']):
                print(f"\n--- Document {i+1} ---")
                print(f"Source Language: {doc_result['source_language']}")
                print(f"Target Language: {doc_result['target_language']}")
                print(f"Processing Time: {doc_result['processing_time']:.2f}s")
                print(f"\nOriginal Text:\n{doc_result['original_text'][:200]}...")
                print(f"\nTranslation:\n{doc_result['translation'][:200]}...")
                if doc_result['summary']:
                    print(f"\nSummary:\n{doc_result['summary']}")
        
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            logger.error(f"Error in interactive mode: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Multilingual Translation and Summarization")
    parser.add_argument("--input", type=str, nargs='+', help="Input file(s) to process")
    parser.add_argument("--target-lang", type=str, default='en', 
                       help="Target language for translation")
    parser.add_argument("--summarize", action='store_true', default=True,
                       help="Generate summaries")
    parser.add_argument("--no-summarize", action='store_true',
                       help="Skip summarization")
    parser.add_argument("--evaluate", action='store_true',
                       help="Run evaluation metrics")
    parser.add_argument("--output", type=str, help="Output file for results")
    parser.add_argument("--srt", type=str, help="Output SRT file for captions")
    parser.add_argument("--interactive", action='store_true',
                       help="Run in interactive mode")
    
    args = parser.parse_args()
    
    # Handle summarization flag
    summarize = args.summarize and not args.no_summarize
    
    if args.interactive:
        interactive_mode()
    elif args.input:
        main(
            input_files=args.input,
            target_language=args.target_lang,
            summarize=summarize,
            evaluate=args.evaluate,
            output_file=args.output,
            srt_file=args.srt
        )
    else:
        # Default to processing sample data
        print("No input files specified. Processing sample data...")
        main(
            input_files=[config.DOCS_FILE],
            target_language=args.target_lang,
            summarize=summarize,
            evaluate=args.evaluate,
            output_file=args.output or os.path.join(config.OUTPUT_DIR, "results.txt"),
            srt_file=args.srt or config.SRT_FILE
        )
