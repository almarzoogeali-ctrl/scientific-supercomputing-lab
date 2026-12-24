@echo off
rem Builds ssl_lab\sslcore.dll with any Visual Studio 2022 or Build Tools installation.
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /std:c++17 /O2 /EHsc /fp:contract /arch:AVX2 /openmp /LD sslcore.cpp /Fe:..\ssl_lab\sslcore.dll || exit /b 1
del sslcore.obj ..\ssl_lab\sslcore.lib ..\ssl_lab\sslcore.exp
