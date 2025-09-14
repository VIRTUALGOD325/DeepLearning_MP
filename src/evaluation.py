"""
Evaluation Metrics for Translation and Summarization
Implements ROUGE, BLEU, and other evaluation metrics
"""

import logging
from typing import List, Dict, Optional, Union
import numpy as np
from rouge_score import rouge_scorer
import sacrebleu
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EvaluationMetrics:
    """Comprehensive evaluation metrics for translation and summarization."""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method1
    
    def calculate_rouge_scores(self, predictions: List[str], references: List[str]) -> Dict[str, Dict[str, float]]:
        """Calculate ROUGE scores for summarization evaluation."""
        if len(predictions) != len(references):
            raise ValueError("Number of predictions and references must be equal")
        
        rouge_scores = {
            'rouge1': {'precision': [], 'recall': [], 'fmeasure': []},
            'rouge2': {'precision': [], 'recall': [], 'fmeasure': []},
            'rougeL': {'precision': [], 'recall': [], 'fmeasure': []}
        }
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            
            for metric in ['rouge1', 'rouge2', 'rougeL']:
                rouge_scores[metric]['precision'].append(scores[metric].precision)
                rouge_scores[metric]['recall'].append(scores[metric].recall)
                rouge_scores[metric]['fmeasure'].append(scores[metric].fmeasure)
        
        # Calculate averages
        for metric in rouge_scores:
            for score_type in rouge_scores[metric]:
                rouge_scores[metric][score_type] = np.mean(rouge_scores[metric][score_type])
        
        return rouge_scores
    
    def calculate_bleu_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU scores for translation evaluation."""
        if len(predictions) != len(references):
            raise ValueError("Number of predictions and references must be equal")
        
        # Tokenize predictions and references
        pred_tokens = [word_tokenize(pred.lower()) for pred in predictions]
        ref_tokens = [[word_tokenize(ref.lower())] for ref in references]
        
        # Calculate BLEU scores
        bleu_scores = []
        for pred, ref in zip(pred_tokens, ref_tokens):
            try:
                bleu = sentence_bleu(ref, pred, smoothing_function=self.smoothing)
                bleu_scores.append(bleu)
            except:
                bleu_scores.append(0.0)
        
        # Calculate SacreBLEU for comparison
        sacrebleu_score = sacrebleu.corpus_bleu(predictions, [references])
        
        return {
            'sentence_bleu': np.mean(bleu_scores),
            'sentence_bleu_std': np.std(bleu_scores),
            'sacrebleu': sacrebleu_score.score,
            'sacrebleu_brevity_penalty': sacrebleu_score.bp,
            'sacrebleu_ratio': sacrebleu_score.ratio
        }
    
    def calculate_meteor_score(self, predictions: List[str], references: List[str]) -> float:
        """Calculate METEOR score (requires nltk and meteor evaluation)."""
        try:
            from nltk.translate.meteor_score import meteor_score
            from nltk.corpus import wordnet
            
            # Download wordnet if not available
            try:
                nltk.download('wordnet', quiet=True)
            except:
                pass
            
            meteor_scores = []
            for pred, ref in zip(predictions, references):
                try:
                    score = meteor_score([ref], pred)
                    meteor_scores.append(score)
                except:
                    meteor_scores.append(0.0)
            
            return np.mean(meteor_scores)
        except ImportError:
            logger.warning("METEOR evaluation not available. Install nltk and meteor evaluation package.")
            return 0.0
    
    def calculate_bert_score(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BERTScore for semantic similarity evaluation."""
        try:
            from bert_score import score as bert_score
            
            P, R, F1 = bert_score(predictions, references, lang="en", verbose=False)
            
            return {
                'bert_precision': P.mean().item(),
                'bert_recall': R.mean().item(),
                'bert_f1': F1.mean().item()
            }
        except ImportError:
            logger.warning("BERTScore not available. Install bert_score package.")
            return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}
    
    def calculate_comprehensive_metrics(self, predictions: List[str], references: List[str], 
                                      task_type: str = "both") -> Dict[str, Union[float, Dict]]:
        """Calculate comprehensive evaluation metrics."""
        results = {}
        
        # ROUGE scores (for summarization)
        if task_type in ["summarization", "both"]:
            try:
                rouge_scores = self.calculate_rouge_scores(predictions, references)
                results['rouge'] = rouge_scores
            except Exception as e:
                logger.error(f"Error calculating ROUGE scores: {e}")
                results['rouge'] = {}
        
        # BLEU scores (for translation)
        if task_type in ["translation", "both"]:
            try:
                bleu_scores = self.calculate_bleu_score(predictions, references)
                results['bleu'] = bleu_scores
            except Exception as e:
                logger.error(f"Error calculating BLEU scores: {e}")
                results['bleu'] = {}
        
        # METEOR score
        try:
            meteor_score = self.calculate_meteor_score(predictions, references)
            results['meteor'] = meteor_score
        except Exception as e:
            logger.error(f"Error calculating METEOR score: {e}")
            results['meteor'] = 0.0
        
        # BERTScore
        try:
            bert_scores = self.calculate_bert_score(predictions, references)
            results['bert'] = bert_scores
        except Exception as e:
            logger.error(f"Error calculating BERTScore: {e}")
            results['bert'] = {}
        
        return results
    
    def evaluate_translation_quality(self, translations: List[str], references: List[str]) -> Dict[str, float]:
        """Evaluate translation quality using multiple metrics."""
        metrics = self.calculate_comprehensive_metrics(translations, references, "translation")
        
        # Extract key metrics for translation
        result = {
            'bleu_score': metrics.get('bleu', {}).get('sentence_bleu', 0.0),
            'sacrebleu_score': metrics.get('bleu', {}).get('sacrebleu', 0.0),
            'meteor_score': metrics.get('meteor', 0.0),
            'bert_f1': metrics.get('bert', {}).get('bert_f1', 0.0)
        }
        
        return result
    
    def evaluate_summarization_quality(self, summaries: List[str], references: List[str]) -> Dict[str, float]:
        """Evaluate summarization quality using multiple metrics."""
        metrics = self.calculate_comprehensive_metrics(summaries, references, "summarization")
        
        # Extract key metrics for summarization
        rouge = metrics.get('rouge', {})
        result = {
            'rouge1_f1': rouge.get('rouge1', {}).get('fmeasure', 0.0),
            'rouge2_f1': rouge.get('rouge2', {}).get('fmeasure', 0.0),
            'rougeL_f1': rouge.get('rougeL', {}).get('fmeasure', 0.0),
            'meteor_score': metrics.get('meteor', 0.0),
            'bert_f1': metrics.get('bert', {}).get('bert_f1', 0.0)
        }
        
        return result
    
    def evaluate_end_to_end(self, original_texts: List[str], translations: List[str], 
                           summaries: List[str], reference_translations: List[str] = None,
                           reference_summaries: List[str] = None) -> Dict[str, Dict[str, float]]:
        """Evaluate end-to-end translation and summarization pipeline."""
        results = {}
        
        # Evaluate translation if references provided
        if reference_translations:
            results['translation'] = self.evaluate_translation_quality(translations, reference_translations)
        
        # Evaluate summarization if references provided
        if reference_summaries:
            results['summarization'] = self.evaluate_summarization_quality(summaries, reference_summaries)
        
        # Calculate overall quality metrics
        if reference_translations and reference_summaries:
            # Combine translation and summarization scores
            trans_scores = results.get('translation', {})
            summ_scores = results.get('summarization', {})
            
            results['overall'] = {
                'combined_bleu_rouge': (trans_scores.get('bleu_score', 0.0) + 
                                       summ_scores.get('rouge1_f1', 0.0)) / 2,
                'combined_meteor': (trans_scores.get('meteor_score', 0.0) + 
                                  summ_scores.get('meteor_score', 0.0)) / 2,
                'combined_bert': (trans_scores.get('bert_f1', 0.0) + 
                                summ_scores.get('bert_f1', 0.0)) / 2
            }
        
        return results
    
    def print_evaluation_report(self, results: Dict[str, Dict[str, float]]):
        """Print a formatted evaluation report."""
        print("\n" + "="*60)
        print("EVALUATION REPORT")
        print("="*60)
        
        for task, metrics in results.items():
            print(f"\n{task.upper()} METRICS:")
            print("-" * 30)
            for metric, value in metrics.items():
                if isinstance(value, float):
                    print(f"{metric:20}: {value:.4f}")
                else:
                    print(f"{metric:20}: {value}")
        
        print("\n" + "="*60)

# Example usage
if __name__ == "__main__":
    # Initialize evaluator
    evaluator = EvaluationMetrics()
    
    # Sample data
    predictions = [
        "This is a sample translation.",
        "Another example of translation."
    ]
    references = [
        "This is a sample reference.",
        "Another example of reference."
    ]
    
    # Evaluate
    results = evaluator.calculate_comprehensive_metrics(predictions, references)
    evaluator.print_evaluation_report(results)
