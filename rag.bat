@echo off
REM ===========================================================================
REM rag.bat - Windows launcher template for the RAG pipeline (Windows only).
REM
REM   This is a CONVENIENCE WRAPPER around the standard Python commands. The
REM   README and MANUAL.md show the exact `python -m uvicorn ...` and
REM   `python main.py ...` commands - those work on every platform with no
REM   wrapper at all. This .bat just reduces typing once you've set up the
REM   paths below.
REM
REM   QUICK START:
REM     1. Edit the VENV and PROJECT lines below to match your install.
REM     2. From a project root that contains this file, type `rag serve`,
REM        `rag console`, `rag query "..."`, etc. (the .bat picks up the
REM        working directory automatically if PROJECT is left blank).
REM
REM   COMMANDS (each BLOCKS its window; run each in a SEPARATE terminal):
REM     rag serve              = start the warm HTTP endpoint on :8051
REM     rag console            = start the management console on :8052 (browser)
REM     rag mcp                = MCP server for agents over stdio; add --http for HTTP
REM     rag web               = start the Streamlit web app (browser UI)
REM     rag query "..."        = one-shot CLI query (cold, human use)
REM     rag chat               = interactive warm CLI loop
REM     rag [anything]         = forwarded to: python main.py [anything]
REM
REM   On 16 GB RAM, only start the ones you actually need right now.
REM ===========================================================================
setlocal

REM --- Edit these two lines to match your local install ---
set "VENV=%USERPROFILE%\.venvs\rag"
set "PROJECT="

REM OCR ingest passes need this if Tesseract is installed in a non-default
REM location; harmless if the env var is unset. Adjust for your install.
set "TESSDATA_PREFIX=%LOCALAPPDATA%\Programs\Tesseract-OCR\tessdata"

if not exist "%VENV%\Scripts\activate.bat" (
    echo [rag.bat] ERROR: venv not found at "%VENV%"
    echo            Edit the VENV line at the top of this file, or activate
    echo            your venv manually before running the python commands.
    exit /b 1
)

call "%VENV%\Scripts\activate.bat"
set "PYEXE=%VENV%\Scripts\python.exe"
if not "%PROJECT%"=="" cd /d "%PROJECT%"

if /i "%~1"=="serve" (
    echo [rag.bat] Starting RAG endpoint on http://127.0.0.1:8051 ...
    echo [rag.bat] Leave this window open. Health: curl.exe http://127.0.0.1:8051/health
    python -m uvicorn serve_api:app --host 127.0.0.1 --port 8051
    goto :end
)

REM Management console for corpus admin (ingest/index/delete/jobs). Browser only.
REM A labelled loop, not an inline ( ) block: %ERRORLEVEL% inside a block is
REM read when the block is parsed, before the console has run.
if /i "%~1"=="console" goto :console

if /i "%~1"=="mcp" (
    REM MCP server for agents. This branch must print NOTHING: over stdio,
    REM stdout is the protocol channel. --http serves HTTP on mcp.port instead.
    "%PYEXE%" mcp_server.py %2 %3 %4
    goto :end
)

if /i "%~1"=="web" (
    echo [rag.bat] Starting Streamlit app - a browser tab will open ...
    streamlit run app.py
    goto :end
)

REM Everything else is forwarded straight to main.py (query, chat, bench, ingest-*, index).
python main.py %*

REM ===========================================================================
REM  Management console (:8052), relaunched in this window on request.
REM
REM  The console's "restart both" button (POST /api/service/restart-all)
REM  restarts :8051, then exits with code 75; this loop starts it again here,
REM  so its log stays in this window and Ctrl+C still stops it. Any other exit
REM  ends the loop. NOETRIX_CONSOLE_SUPERVISOR tells the console a launcher
REM  will relaunch it - without it the button refuses rather than just stop
REM  the console. The 75 must match CONSOLE_RESTART_EXIT in manage_api.py.
REM ===========================================================================
:console
set "NOETRIX_CONSOLE_SUPERVISOR=rag.bat"
:console_loop
echo [rag.bat] Starting management console on http://127.0.0.1:8052 ...
echo [rag.bat] Open that URL in a browser. Leave this window open.
"%PYEXE%" -m uvicorn manage_api:app --host 127.0.0.1 --port 8052
if "%ERRORLEVEL%"=="75" (
    echo [rag.bat] The console asked to be restarted - relaunching ...
    goto :console_loop
)
goto :end

:end
endlocal
