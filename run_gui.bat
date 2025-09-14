@echo off
echo Starting Multilingual Translation & Summarization GUI...
echo.
echo This will open your web browser to the application.
echo If it doesn't open automatically, go to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the application
echo.

python -m streamlit run gui.py --server.port=8501 --server.address=localhost

pause
