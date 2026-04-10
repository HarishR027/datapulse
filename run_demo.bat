@echo off
echo ========================================================
echo DataPulse: Real-Time Behavioral Drift Detection System
echo ========================================================
echo.

echo Installing requirements...
pip install -r requirements.txt

echo.
echo Starting Streamlit Dashboard...
streamlit run app.py

pause
