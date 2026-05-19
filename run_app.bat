@echo off
echo Starting Hybrid NER Flask Application...
echo.
echo Python version:
python --version
echo.
echo Activating virtual environment...
call venv\Scripts\activate
echo.
echo ============================================
echo LOADING FLAIR MODEL - This may take 1-2 minutes on first run
echo The model (244MB) will be downloaded and cached automatically
echo Please wait while the model loads...
echo ============================================
echo.
echo Starting Flask app...
echo Open your browser and go to: http://127.0.0.1:5000
echo Press Ctrl+C to stop the server
echo.
python app.py
pause