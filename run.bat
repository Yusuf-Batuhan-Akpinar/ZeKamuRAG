@echo off
REM TÜBİTAK RAG Projesi Başlatma Scripti (Windows)

echo ========================================
echo TÜBİTAK RAG Sistemi Başlatılıyor...
echo ========================================
echo.

REM API Key kontrolü
if "%GEMINI_API_KEY%%GROQ_API_KEY%"=="" if not exist .env (
    echo HATA: GEMINI_API_KEY tanimlanmamis ve .env dosyasi yok!
    echo.
    echo .env.example dosyasini .env olarak kopyalayip anahtarinizi yazin:
    echo copy .env.example .env
    echo.
    pause
    exit /b 1
)

REM Streamlit uygulamasını başlat
echo Streamlit uygulamasi baslatiliyor...
streamlit run app.py

pause
