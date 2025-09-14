"""
FastAPI Web Interface for Real-Time Multilingual Translation and Summarization
Provides REST API endpoints for processing multimedia files
"""

import os
import tempfile
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
import asyncio
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from src.translation_pipeline import MultilingualTranslationPipeline
from src.multimedia_processor import MultimediaProcessor
from src.data_utils import process_multimedia_input, save_translation_results
from src.evaluation import EvaluationMetrics
from src import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Real-Time Multilingual Translation & Summarization API",
    description="API for translating and summarizing multimedia content in real-time",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for caching
pipeline_cache = {}
processor_cache = {}

# Pydantic models
class TranslationRequest(BaseModel):
    text: str
    target_language: str = "en"
    source_language: Optional[str] = None
    summarize: bool = True

class TranslationResponse(BaseModel):
    original_text: str
    translation: str
    summary: Optional[str] = None
    source_language: str
    target_language: str
    processing_time: float

class FileProcessingResponse(BaseModel):
    file_name: str
    file_type: str
    results: List[TranslationResponse]
    total_processing_time: float
    status: str

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    supported_languages: Dict[str, str]
    supported_formats: Dict[str, List[str]]

# Utility functions
def get_pipeline():
    """Get or create translation pipeline."""
    if 'pipeline' not in pipeline_cache:
        pipeline_cache['pipeline'] = MultilingualTranslationPipeline()
    return pipeline_cache['pipeline']

def get_processor():
    """Get or create multimedia processor."""
    if 'processor' not in processor_cache:
        processor_cache['processor'] = MultimediaProcessor()
    return processor_cache['processor']

def validate_file_type(filename: str) -> bool:
    """Validate if file type is supported."""
    file_ext = Path(filename).suffix.lower()
    all_extensions = []
    for extensions in config.SUPPORTED_FORMATS.values():
        all_extensions.extend(extensions)
    return file_ext in all_extensions

def save_uploaded_file(upload_file: UploadFile) -> str:
    """Save uploaded file to temporary location."""
    file_ext = Path(upload_file.filename).suffix.lower()
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext)
    
    with open(temp_file.name, "wb") as buffer:
        content = upload_file.file.read()
        buffer.write(content)
    
    return temp_file.name

# API Endpoints

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with API information."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        supported_languages=config.SUPPORTED_LANGUAGES,
        supported_formats=config.SUPPORTED_FORMATS
    )

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now()}

@app.get("/languages")
async def get_supported_languages():
    """Get list of supported languages."""
    return config.SUPPORTED_LANGUAGES

@app.get("/formats")
async def get_supported_formats():
    """Get list of supported file formats."""
    return config.SUPPORTED_FORMATS

@app.post("/translate/text", response_model=TranslationResponse)
async def translate_text(request: TranslationRequest):
    """Translate and optionally summarize text."""
    try:
        pipeline = get_pipeline()
        
        start_time = datetime.now()
        result = pipeline.process_document(
            text=request.text,
            target_language=request.target_language,
            source_language=request.source_language,
            summarize=request.summarize
        )
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return TranslationResponse(
            original_text=result['original_text'],
            translation=result['translation'],
            summary=result.get('summary'),
            source_language=result['source_language'],
            target_language=result['target_language'],
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"Error in text translation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/translate/file", response_model=FileProcessingResponse)
async def translate_file(
    file: UploadFile = File(...),
    target_language: str = Form("en"),
    summarize: bool = Form(True),
    background_tasks: BackgroundTasks = None
):
    """Translate and optionally summarize uploaded file."""
    try:
        # Validate file type
        if not validate_file_type(file.filename):
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Supported formats: {list(config.SUPPORTED_FORMATS.keys())}"
            )
        
        # Save uploaded file
        temp_file_path = save_uploaded_file(file)
        
        try:
            # Process file
            start_time = datetime.now()
            df = process_multimedia_input(temp_file_path)
            
            if df.empty:
                raise HTTPException(status_code=400, detail="No text could be extracted from the file")
            
            pipeline = get_pipeline()
            results = []
            
            for idx, row in df.iterrows():
                text = row['clean_text']
                if not text.strip():
                    continue
                
                result = pipeline.process_document(
                    text=text,
                    target_language=target_language,
                    summarize=summarize
                )
                
                results.append(TranslationResponse(
                    original_text=result['original_text'],
                    translation=result['translation'],
                    summary=result.get('summary'),
                    source_language=result['source_language'],
                    target_language=result['target_language'],
                    processing_time=0.0  # Individual processing time not tracked
                ))
            
            total_processing_time = (datetime.now() - start_time).total_seconds()
            
            return FileProcessingResponse(
                file_name=file.filename,
                file_type=df.iloc[0]['file_type'] if not df.empty else 'unknown',
                results=results,
                total_processing_time=total_processing_time,
                status="completed"
            )
        
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in file translation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/translate/files", response_model=List[FileProcessingResponse])
async def translate_multiple_files(
    files: List[UploadFile] = File(...),
    target_language: str = Form("en"),
    summarize: bool = Form(True)
):
    """Translate and optionally summarize multiple uploaded files."""
    try:
        results = []
        
        for file in files:
            # Validate file type
            if not validate_file_type(file.filename):
                results.append(FileProcessingResponse(
                    file_name=file.filename,
                    file_type="unsupported",
                    results=[],
                    total_processing_time=0.0,
                    status="error: unsupported file type"
                ))
                continue
            
            # Process each file
            try:
                temp_file_path = save_uploaded_file(file)
                
                try:
                    start_time = datetime.now()
                    df = process_multimedia_input(temp_file_path)
                    
                    if df.empty:
                        results.append(FileProcessingResponse(
                            file_name=file.filename,
                            file_type="unknown",
                            results=[],
                            total_processing_time=0.0,
                            status="error: no text extracted"
                        ))
                        continue
                    
                    pipeline = get_pipeline()
                    file_results = []
                    
                    for idx, row in df.iterrows():
                        text = row['clean_text']
                        if not text.strip():
                            continue
                        
                        result = pipeline.process_document(
                            text=text,
                            target_language=target_language,
                            summarize=summarize
                        )
                        
                        file_results.append(TranslationResponse(
                            original_text=result['original_text'],
                            translation=result['translation'],
                            summary=result.get('summary'),
                            source_language=result['source_language'],
                            target_language=result['target_language'],
                            processing_time=0.0
                        ))
                    
                    total_processing_time = (datetime.now() - start_time).total_seconds()
                    
                    results.append(FileProcessingResponse(
                        file_name=file.filename,
                        file_type=df.iloc[0]['file_type'] if not df.empty else 'unknown',
                        results=file_results,
                        total_processing_time=total_processing_time,
                        status="completed"
                    ))
                
                finally:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
            
            except Exception as e:
                logger.error(f"Error processing file {file.filename}: {e}")
                results.append(FileProcessingResponse(
                    file_name=file.filename,
                    file_type="unknown",
                    results=[],
                    total_processing_time=0.0,
                    status=f"error: {str(e)}"
                ))
        
        return results
    
    except Exception as e:
        logger.error(f"Error in multiple file translation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate")
async def evaluate_translation(
    predictions: List[str],
    references: List[str],
    task_type: str = "both"
):
    """Evaluate translation/summarization quality using multiple metrics."""
    try:
        if len(predictions) != len(references):
            raise HTTPException(status_code=400, detail="Number of predictions and references must be equal")
        
        evaluator = EvaluationMetrics()
        results = evaluator.calculate_comprehensive_metrics(predictions, references, task_type)
        
        return results
    
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download processed results file."""
    file_path = os.path.join(config.OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type='application/octet-stream'
    )

@app.post("/process/batch")
async def process_batch_files(
    file_paths: List[str],
    target_language: str = "en",
    summarize: bool = True,
    background_tasks: BackgroundTasks = None
):
    """Process multiple files from server paths (for batch processing)."""
    try:
        results = []
        
        for file_path in file_paths:
            if not os.path.exists(file_path):
                results.append({
                    "file_path": file_path,
                    "status": "error: file not found",
                    "results": []
                })
                continue
            
            try:
                start_time = datetime.now()
                df = process_multimedia_input(file_path)
                
                if df.empty:
                    results.append({
                        "file_path": file_path,
                        "status": "error: no text extracted",
                        "results": []
                    })
                    continue
                
                pipeline = get_pipeline()
                file_results = []
                
                for idx, row in df.iterrows():
                    text = row['clean_text']
                    if not text.strip():
                        continue
                    
                    result = pipeline.process_document(
                        text=text,
                        target_language=target_language,
                        summarize=summarize
                    )
                    
                    file_results.append({
                        "original_text": result['original_text'],
                        "translation": result['translation'],
                        "summary": result.get('summary'),
                        "source_language": result['source_language'],
                        "target_language": result['target_language']
                    })
                
                processing_time = (datetime.now() - start_time).total_seconds()
                
                results.append({
                    "file_path": file_path,
                    "status": "completed",
                    "processing_time": processing_time,
                    "results": file_results
                })
            
            except Exception as e:
                logger.error(f"Error processing file {file_path}: {e}")
                results.append({
                    "file_path": file_path,
                    "status": f"error: {str(e)}",
                    "results": []
                })
        
        return {"batch_results": results}
    
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "status": "error"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "status": "error"}
    )

# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    logger.info("Starting up API server...")
    # Pre-load models
    get_pipeline()
    get_processor()
    logger.info("API server started successfully")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down API server...")
    # Clean up any resources if needed
    logger.info("API server shutdown complete")

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=config.API_CONFIG['host'],
        port=config.API_CONFIG['port'],
        reload=True,
        log_level="info"
    )
