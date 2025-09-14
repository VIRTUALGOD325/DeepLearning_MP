"""
Streamlit GUI for Real-Time Multilingual Translation and Summarization
Modern web-based interface for processing multimedia files
"""

import streamlit as st
import os
import tempfile
import time
import pandas as pd
from pathlib import Path
import base64
from typing import List, Dict
import plotly.express as px
import plotly.graph_objects as go

# Import our modules
from src.translation_pipeline import MultilingualTranslationPipeline
from src.multimedia_processor import MultimediaProcessor
from src.data_utils import process_multimedia_input, save_translation_results
from src.evaluation import EvaluationMetrics
from src import config

# Page configuration
st.set_page_config(
    page_title="Multilingual Translation & Summarization",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .file-info {
        background-color: #e9ecef;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'processing_results' not in st.session_state:
    st.session_state.processing_results = []
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []

@st.cache_resource
def load_models():
    """Load models with caching."""
    with st.spinner("Loading AI models... This may take a few minutes on first run."):
        pipeline = MultilingualTranslationPipeline()
        processor = MultimediaProcessor()
    return pipeline, processor

def initialize_models():
    """Initialize models if not already loaded."""
    if st.session_state.pipeline is None:
        st.session_state.pipeline, st.session_state.processor = load_models()

def get_file_icon(file_type: str) -> str:
    """Get appropriate icon for file type."""
    icons = {
        'pdf': '📄',
        'word': '📝',
        'text': '📃',
        'audio': '🎵',
        'video': '🎬'
    }
    return icons.get(file_type, '📁')

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes/1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes/(1024**2):.1f} MB"
    else:
        return f"{size_bytes/(1024**3):.1f} GB"

def create_download_link(data: str, filename: str, mime_type: str) -> str:
    """Create download link for data."""
    b64 = base64.b64encode(data.encode()).decode()
    return f'<a href="data:{mime_type};base64,{b64}" download="{filename}">Download {filename}</a>'

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🌍 Multilingual Translation & Summarization</h1>', unsafe_allow_html=True)
    st.markdown("**Real-time AI-powered translation and summarization for PDF, TXT, WORD, VIDEO, and AUDIO files**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Language selection
        target_language = st.selectbox(
            "Target Language",
            options=list(config.SUPPORTED_LANGUAGES.keys()),
            format_func=lambda x: f"{x.upper()} - {config.SUPPORTED_LANGUAGES[x]}",
            index=0
        )
        
        # Processing options
        st.subheader("Processing Options")
        generate_summary = st.checkbox("Generate Summary", value=True)
        enable_evaluation = st.checkbox("Enable Evaluation Metrics", value=False)
        
        # Model settings
        st.subheader("Model Settings")
        chunk_size = st.slider("Text Chunk Size", 100, 1000, 500, 50)
        max_file_size = st.slider("Max File Size (MB)", 1, 100, 50, 1)
        
        # Display supported formats
        st.subheader("Supported Formats")
        for format_type, extensions in config.SUPPORTED_FORMATS.items():
            st.write(f"**{format_type.title()}:** {', '.join(extensions)}")
    
    # Main content area
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📁 File Upload", "📝 Text Input", "📊 Results", "📈 Analytics", "ℹ️ About"])
    
    with tab1:
        st.header("Upload Files")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Choose files to process",
            type=['txt', 'pdf', 'docx', 'mp3', 'wav', 'mp4', 'avi'],
            accept_multiple_files=True,
            help="Upload PDF, TXT, WORD, VIDEO, or AUDIO files"
        )
        
        if uploaded_files:
            st.subheader("📋 Uploaded Files")
            
            # Display file information
            file_info = []
            for file in uploaded_files:
                file_size = len(file.getvalue())
                if file_size > max_file_size * 1024 * 1024:
                    st.error(f"❌ {file.name} is too large ({format_file_size(file_size)}). Max size: {max_file_size}MB")
                    continue
                
                file_type = st.session_state.processor.get_file_type(file.name) if st.session_state.processor else 'unknown'
                file_info.append({
                    'name': file.name,
                    'size': file_size,
                    'type': file_type,
                    'icon': get_file_icon(file_type)
                })
            
            # Display files in a nice format
            for info in file_info:
                col1, col2, col3 = st.columns([1, 4, 2])
                with col1:
                    st.write(f"{info['icon']}")
                with col2:
                    st.write(f"**{info['name']}**")
                with col3:
                    st.write(f"{format_file_size(info['size'])} | {info['type'].upper()}")
            
            # Process files button
            if st.button("🚀 Process Files", type="primary"):
                if not st.session_state.pipeline:
                    initialize_models()
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                total_files = len(uploaded_files)
                
                for i, file in enumerate(uploaded_files):
                    status_text.text(f"Processing {file.name}...")
                    
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp_file:
                        tmp_file.write(file.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    try:
                        # Process file
                        df = process_multimedia_input(tmp_file_path)
                        
                        if not df.empty:
                            for idx, row in df.iterrows():
                                text = row['clean_text']
                                if not text.strip():
                                    continue
                                
                                result = st.session_state.pipeline.process_document(
                                    text=text,
                                    target_language=target_language,
                                    source_language='en',  # Assume English for now
                                    summarize=generate_summary
                                )
                                
                                result.update({
                                    'file_name': file.name,
                                    'file_type': row['file_type'],
                                    'text_length': len(text)
                                })
                                
                                results.append(result)
                        
                        # Clean up temp file
                        os.unlink(tmp_file_path)
                    
                    except Exception as e:
                        st.error(f"Error processing {file.name}: {str(e)}")
                    
                    progress_bar.progress((i + 1) / total_files)
                
                st.session_state.processing_results = results
                status_text.text("✅ Processing complete!")
                
                # Display results summary
                if results:
                    st.success(f"Successfully processed {len(results)} documents from {total_files} files")
                else:
                    st.warning("No text could be extracted from the uploaded files")
    
    with tab2:
        st.header("Text Input")
        
        # Text input area
        input_text = st.text_area(
            "Enter text to translate and summarize",
            height=200,
            placeholder="Paste your text here..."
        )
        
        if st.button("🔄 Process Text", type="primary"):
            if not input_text.strip():
                st.warning("Please enter some text to process")
            else:
                if not st.session_state.pipeline:
                    initialize_models()
                
                with st.spinner("Processing text..."):
                    result = st.session_state.pipeline.process_document(
                        text=input_text,
                        target_language=target_language,
                        source_language='en',  # Assume English for now
                        summarize=generate_summary
                    )
                    
                    result.update({
                        'file_name': 'Text Input',
                        'file_type': 'text',
                        'text_length': len(input_text)
                    })
                    
                    st.session_state.processing_results = [result]
                    st.success("Text processed successfully!")
    
    with tab3:
        st.header("📊 Processing Results")
        
        if not st.session_state.processing_results:
            st.info("No results to display. Please process some files or text first.")
        else:
            results = st.session_state.processing_results
            
            # Summary statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Documents", len(results))
            with col2:
                avg_length = sum(r['text_length'] for r in results) / len(results)
                st.metric("Avg Text Length", f"{avg_length:.0f} chars")
            with col3:
                languages = set(r['source_language'] for r in results)
                st.metric("Source Languages", len(languages))
            with col4:
                total_time = sum(r.get('processing_time', 0) for r in results)
                st.metric("Total Time", f"{total_time:.2f}s")
            
            # Display results
            for i, result in enumerate(results):
                with st.expander(f"📄 Document {i+1} - {result['file_name']}", expanded=i==0):
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.subheader("📝 Original Text")
                        st.text_area("Original Text", result['original_text'], height=150, key=f"original_{i}")
                        
                        
                        
                        st.write(f"**Source Language:** {result['source_language'].upper()}")
                        st.write(f"**Text Length:** {result['text_length']} characters")
                    
                    with col2:
                        st.subheader("🔄 Translation")
                        st.text_area("Translation", result['translation'], height=150, key=f"translation_{i}")
                        
                        if result.get('summary'):
                            st.subheader("📋 Summary")
                            st.text_area("Summary", result['summary'], height=100, key=f"summary_{i}")
                        
                        st.write(f"**Target Language:** {result['target_language'].upper()}")
                        if 'processing_time' in result:
                            st.write(f"**Processing Time:** {result['processing_time']:.2f}s")
            
            # Download results
            st.subheader("💾 Download Results")
            
            # Create downloadable content
            results_text = ""
            for i, result in enumerate(results):
                results_text += f"=== Document {i+1} ===\n"
                results_text += f"File: {result['file_name']}\n"
                results_text += f"Source Language: {result['source_language']}\n"
                results_text += f"Target Language: {result['target_language']}\n\n"
                results_text += f"Original Text:\n{result['original_text']}\n\n"
                results_text += f"Translation:\n{result['translation']}\n\n"
                if result.get('summary'):
                    results_text += f"Summary:\n{result['summary']}\n\n"
                results_text += "-" * 50 + "\n\n"
            
            # Download buttons
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="📄 Download as Text",
                    data=results_text,
                    file_name="translation_results.txt",
                    mime="text/plain"
                )
            
            with col2:
                # Create CSV for structured data
                csv_data = pd.DataFrame(results)
                csv_string = csv_data.to_csv(index=False)
                st.download_button(
                    label="📊 Download as CSV",
                    data=csv_string,
                    file_name="translation_results.csv",
                    mime="text/csv"
                )
    
    with tab4:
        st.header("📈 Analytics & Insights")
        
        if not st.session_state.processing_results:
            st.info("No data available for analytics. Please process some files first.")
        else:
            results = st.session_state.processing_results
            
            # Language distribution
            st.subheader("🌍 Language Distribution")
            source_langs = [r['source_language'] for r in results]
            lang_counts = pd.Series(source_langs).value_counts()
            
            fig_lang = px.pie(
                values=lang_counts.values,
                names=lang_counts.index,
                title="Source Languages"
            )
            st.plotly_chart(fig_lang, use_container_width=True)
            
            # Text length distribution
            st.subheader("📏 Text Length Distribution")
            text_lengths = [r['text_length'] for r in results]
            
            fig_length = px.histogram(
                x=text_lengths,
                title="Distribution of Text Lengths",
                labels={'x': 'Text Length (characters)', 'y': 'Count'}
            )
            st.plotly_chart(fig_length, use_container_width=True)
            
            # Processing time analysis
            processing_times = [r.get('processing_time', 0) for r in results if 'processing_time' in r]
            if processing_times:
                st.subheader("⏱️ Processing Time Analysis")
                
                col1, col2 = st.columns(2)
                with col1:
                    avg_time = sum(processing_times) / len(processing_times)
                    st.metric("Average Processing Time", f"{avg_time:.2f}s")
                
                with col2:
                    max_time = max(processing_times)
                    st.metric("Maximum Processing Time", f"{max_time:.2f}s")
                
                fig_time = px.bar(
                    x=list(range(len(processing_times))),
                    y=processing_times,
                    title="Processing Time per Document",
                    labels={'x': 'Document Index', 'y': 'Processing Time (seconds)'}
                )
                st.plotly_chart(fig_time, use_container_width=True)
    
    with tab5:
        st.header("ℹ️ About This Application")
        
        st.markdown("""
        ### 🌍 Multilingual Translation & Summarization Tool
        
        This application uses state-of-the-art AI models to provide real-time translation and summarization 
        of multimedia content in multiple languages.
        
        #### ✨ Features
        - **Multi-format Support**: PDF, TXT, WORD, VIDEO, AUDIO files
        - **Real-time Processing**: Fast translation and summarization
        - **Multilingual**: Supports 12+ languages
        - **AI-Powered**: Uses transformer models (mBART, MT5, Whisper)
        - **User-Friendly**: Intuitive web interface
        
        #### 🛠️ Technology Stack
        - **Backend**: Python, PyTorch, Transformers
        - **Frontend**: Streamlit
        - **Models**: mBART, MT5, Whisper, MarianMT
        - **Evaluation**: ROUGE, BLEU, METEOR, BERTScore
        
        #### 📊 Supported Languages
        """)
        
        # Display supported languages
        lang_cols = st.columns(3)
        for i, (code, name) in enumerate(config.SUPPORTED_LANGUAGES.items()):
            with lang_cols[i % 3]:
                st.write(f"• **{code.upper()}** - {name}")
        
        st.markdown("""
        #### 🚀 Getting Started
        1. Upload your files or paste text
        2. Select target language
        3. Choose processing options
        4. Click "Process" to get results
        5. Download or view results
        
        #### 📝 File Format Support
        """)
        
        # Display supported formats
        for format_type, extensions in config.SUPPORTED_FORMATS.items():
            st.write(f"**{format_type.title()}:** {', '.join(extensions)}")
        
        st.markdown("""
        #### 🔧 Technical Details
        - **Max File Size**: 100MB
        - **Text Chunk Size**: 500 characters (configurable)
        - **Processing**: Real-time with GPU acceleration
        - **Output**: Translation + Summary + Analytics
        
        ---
        **Built with ❤️ using Streamlit and Transformers**
        """)

if __name__ == "__main__":
    main()
