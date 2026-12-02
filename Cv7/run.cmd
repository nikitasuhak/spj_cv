@echo off
setlocal
rem Nastavenie ciest platnych aj pri spusteni z ineho adresara.
set "PROJECT=%~dp0"
set "PYTHON=%PROJECT%.venv\Scripts\python.exe"
set "SCRIPT="

rem Vyber skriptu podla zadaneho prikazu.
if "%~1"=="" goto help
if /i "%~1"=="help" goto help
if /i "%~1"=="answer" set "SCRIPT=llm_rag.py"
if /i "%~1"=="search" set "SCRIPT=retrieval.py"
if /i "%~1"=="eval" set "SCRIPT=RAG.py"
if not defined SCRIPT (
    echo Unknown command. Use run.cmd help.
    exit /b 2
)

if not exist "%PYTHON%" (
    echo Python was not found in the project's .venv folder.
    exit /b 1
)

"%PYTHON%" -B -X utf8 "%PROJECT%%SCRIPT%"
exit /b %errorlevel%

:help
echo Usage: run.cmd answer ^| search ^| eval
echo   answer  Ask a question about Esperanto and generate a RAG answer.
echo   search  Show matching chunks from the Esperanto article.
echo   eval    Repeat the comparison on five questions and 17 articles.
exit /b 0
