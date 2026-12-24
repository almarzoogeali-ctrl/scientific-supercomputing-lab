@echo off
cd /d "%~dp0.."
if exist .venv\Scripts\python.exe (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
call core\build.cmd || exit /b 1
cd /d "%~dp0.."
%PY% -m PyInstaller --noconfirm --log-level WARN --distpath dist --workpath build packaging\ssl.spec || exit /b 1
echo Built dist\SSL\SSL.exe
