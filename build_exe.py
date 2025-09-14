"""
PyInstaller Build Script for Multilingual Translation & Summarization GUI
Creates a standalone EXE file with all dependencies
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def install_pyinstaller():
    """Install PyInstaller if not already installed."""
    try:
        import PyInstaller
        print("✅ PyInstaller is already installed")
    except ImportError:
        print("📦 Installing PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
        print("✅ PyInstaller installed successfully")

def create_spec_file():
    """Create PyInstaller spec file for the application."""
    spec_content = '''# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

a = Analysis(
    ['gui.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('src', 'src'),
        ('data', 'data'),
        ('output', 'output'),
        ('models', 'models'),
        ('temp', 'temp'),
    ],
    hiddenimports=[
        'streamlit',
        'plotly',
        'torch',
        'transformers',
        'librosa',
        'speech_recognition',
        'whisper',
        'moviepy',
        'PyPDF2',
        'docx',
        'pandas',
        'numpy',
        'scikit-learn',
        'spacy',
        'nltk',
        'rouge_score',
        'sacrebleu',
        'bert_score',
        'cv2',
        'magic',
        'pydub',
        'ffmpeg',
        'datasets',
        'rouge-score',
        'sacrebleu',
        'ffmpeg-python',
        'python-magic',
        'opencv-python',
        'python-docx',
        'PyPDF2',
        'moviepy',
        'librosa',
        'speech_recognition',
        'pydub',
        'opencv-python',
        'fastapi',
        'uvicorn',
        'streamlit',
        'plotly',
        'datasets',
        'rouge-score',
        'sacrebleu',
        'ffmpeg-python',
        'whisper',
        'python-magic',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='MultilingualTranslator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico' if os.path.exists('icon.ico') else None,
)
'''
    
    with open('MultilingualTranslator.spec', 'w') as f:
        f.write(spec_content)
    
    print("✅ PyInstaller spec file created")

def create_launcher_script():
    """Create a launcher script for the EXE."""
    launcher_content = '''import os
import sys
import subprocess
from pathlib import Path

def main():
    """Launch the Streamlit GUI application."""
    # Get the directory where the EXE is located
    if getattr(sys, 'frozen', False):
        # Running as compiled EXE
        base_path = Path(sys._MEIPASS)
    else:
        # Running as script
        base_path = Path(__file__).parent
    
    # Set up environment
    os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'
    os.environ['STREAMLIT_SERVER_PORT'] = '8501'
    os.environ['STREAMLIT_SERVER_ADDRESS'] = 'localhost'
    
    # Change to the application directory
    os.chdir(base_path)
    
    # Launch Streamlit
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'gui.py',
            '--server.port=8501',
            '--server.address=localhost',
            '--server.headless=true',
            '--browser.gatherUsageStats=false'
        ])
    except Exception as e:
        print(f"Error launching application: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
'''
    
    with open('launcher.py', 'w') as f:
        f.write(launcher_content)
    
    print("✅ Launcher script created")

def create_build_script():
    """Create a build script for easy EXE creation."""
    build_script = '''@echo off
echo Building Multilingual Translation & Summarization EXE...
echo.

REM Install PyInstaller if not present
python -m pip install pyinstaller

REM Clean previous builds
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
if exist "MultilingualTranslator.spec" del "MultilingualTranslator.spec"

REM Run the build script
python build_exe.py

REM Build the EXE
pyinstaller MultilingualTranslator.spec

echo.
echo Build complete! Check the 'dist' folder for the EXE file.
echo.
pause
'''
    
    with open('build.bat', 'w') as f:
        f.write(build_script)
    
    print("✅ Build script created (build.bat)")

def create_requirements_exe():
    """Create requirements file specifically for EXE build."""
    exe_requirements = '''# Core dependencies
streamlit>=1.28.0
plotly>=5.15.0
pandas>=1.5.0
numpy>=1.24.0

# AI/ML libraries
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0

# Multimedia processing
PyPDF2>=3.0.0
python-docx>=0.8.11
moviepy>=1.0.3
librosa>=0.10.0
speech_recognition>=3.10.0
pydub>=0.25.1
opencv-python>=4.8.0
ffmpeg-python>=0.2.0
whisper>=1.1.10

# NLP libraries
spacy>=3.6.0
nltk>=3.8.0
rouge-score>=0.1.2
sacrebleu>=2.3.0
bert-score>=0.3.13

# File handling
python-magic>=0.4.27

# Web framework (for API)
fastapi>=0.100.0
uvicorn>=0.23.0

# PyInstaller
pyinstaller>=5.13.0
'''
    
    with open('requirements_exe.txt', 'w') as f:
        f.write(exe_requirements)
    
    print("✅ EXE requirements file created")

def create_readme_exe():
    """Create README for EXE users."""
    readme_content = '''# Multilingual Translation & Summarization - EXE Version

## 🚀 Quick Start

1. **Download** the EXE file from the `dist` folder
2. **Run** `MultilingualTranslator.exe`
3. **Wait** for the application to load (first run may take a few minutes)
4. **Open** your browser and go to `http://localhost:8501`
5. **Upload** your files or paste text to get started!

## 📁 Supported File Formats

- **Text**: .txt, .csv
- **Documents**: .pdf, .docx, .doc
- **Audio**: .wav, .mp3, .m4a, .flac, .ogg
- **Video**: .mp4, .avi, .mov, .mkv, .webm

## 🌍 Supported Languages

- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Italian (it)
- Portuguese (pt)
- Russian (ru)
- Chinese (zh)
- Japanese (ja)
- Korean (ko)
- Arabic (ar)
- Hindi (hi)

## ⚙️ System Requirements

- **OS**: Windows 10/11 (64-bit)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 5GB free space
- **Internet**: Required for first-time model download

## 🔧 Troubleshooting

### Application won't start
- Make sure you have enough RAM (8GB+)
- Check Windows Defender isn't blocking the application
- Try running as administrator

### Slow performance
- Close other applications to free up RAM
- The first run downloads AI models (this is normal)
- Subsequent runs will be faster

### Browser doesn't open automatically
- Manually open your browser
- Go to `http://localhost:8501`
- If port 8501 is busy, try `http://localhost:8502`

## 📞 Support

If you encounter issues:
1. Check the console output for error messages
2. Ensure all system requirements are met
3. Try restarting the application
4. Check Windows Event Viewer for system errors

## 🎯 Features

- **Real-time Translation**: Instant multilingual translation
- **Smart Summarization**: AI-powered text summarization
- **Multi-format Support**: Handle various file types
- **Analytics Dashboard**: View processing statistics
- **Export Results**: Download translations and summaries

## 🔒 Privacy

- All processing happens locally on your computer
- No data is sent to external servers
- Files are processed in memory and not stored permanently

---

**Built with ❤️ using Python, Streamlit, and Transformers**
'''
    
    with open('README_EXE.md', 'w') as f:
        f.write(readme_content)
    
    print("✅ EXE README created")

def main():
    """Main build function."""
    print("🔨 Building Multilingual Translation & Summarization EXE")
    print("=" * 60)
    
    # Install PyInstaller
    install_pyinstaller()
    
    # Create necessary files
    create_spec_file()
    create_launcher_script()
    create_build_script()
    create_requirements_exe()
    create_readme_exe()
    
    print("\n✅ Build preparation complete!")
    print("\n📋 Next steps:")
    print("1. Run: python build_exe.py")
    print("2. Run: pyinstaller MultilingualTranslator.spec")
    print("3. Or simply run: build.bat")
    print("\n📁 The EXE will be created in the 'dist' folder")
    print("📖 Check README_EXE.md for user instructions")

if __name__ == "__main__":
    main()
