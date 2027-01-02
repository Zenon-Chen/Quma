@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Quma-XeLP Zero-Dependency Build Script (Intel Gen12.2 Xe-LP / UHD 770)
REM
REM Zero external GPU SDKs required (no Intel oneAPI / SYCL / OpenCL SDK).
REM The resulting binary links strictly against KERNEL32.dll and dynamically
REM loads Windows System32 ze_loader.dll (Level Zero) + lazy OpenCL.dll (IGC).
REM
REM Usage:
REM   build.bat           Auto-detect MSVC (cl.exe) first, then MinGW (g++.exe)
REM   build.bat msvc      Force MSVC (/std:c++17 /O2 /MT /EHsc /W4 /WX)
REM   build.bat mingw     Force MinGW-w64 GCC (-std=c++17 -O2 -Wall -Wextra -Werror)
REM ============================================================================

set "ROOT=%~dp0"
set "OUT_DIR=%ROOT%build"
set "OUT_EXE=%OUT_DIR%\quma_xelp.exe"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=auto"

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

if /I "%MODE%"=="msvc" goto :try_msvc
if /I "%MODE%"=="mingw" goto :try_mingw
if /I "%MODE%"=="auto" goto :try_msvc

echo [Quma-XeLP] ERROR: Unknown mode "%MODE%". Expected auto, msvc, or mingw.
exit /b 1

:try_msvc
where cl.exe >nul 2>&1
if not errorlevel 1 goto :build_msvc

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VS_DIR=%%I"
    )
    if defined VS_DIR (
        if exist "!VS_DIR!\VC\Auxiliary\Build\vcvars64.bat" (
            echo [Quma-XeLP] Initializing MSVC x64 toolchain from "!VS_DIR!" ...
            call "!VS_DIR!\VC\Auxiliary\Build\vcvars64.bat" >nul
            if not errorlevel 1 goto :build_msvc
        )
    )
)

if /I "%MODE%"=="msvc" (
    echo [Quma-XeLP] ERROR: MSVC cl.exe not found. Run from x64 Native Tools Command Prompt or install VS Build Tools.
    exit /b 1
)
goto :try_mingw

:build_msvc
echo [Quma-XeLP] Building with MSVC (/std:c++17 /O2 /MT /EHsc /W4 /WX, KERNEL32.dll only) ...
cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /WX /D_CRT_SECURE_NO_WARNINGS /Fo"%OUT_DIR%\\" /I"%ROOT%src" "%ROOT%src\main.cpp" kernel32.lib /Fe:"%OUT_EXE%"
if errorlevel 1 exit /b 1
echo [Quma-XeLP] Build complete: %OUT_EXE%
echo [Quma-XeLP] Tip: Run "dumpbin /dependents %OUT_EXE%" to verify KERNEL32.dll-only imports.
exit /b 0

:try_mingw
where g++.exe >nul 2>&1
if errorlevel 1 (
    echo [Quma-XeLP] ERROR: Neither MSVC cl.exe nor MinGW-w64 g++.exe was found.
    echo [Quma-XeLP]        Install Visual Studio C++ Build Tools or MinGW-w64 GCC.
    exit /b 1
)
echo [Quma-XeLP] Building with MinGW-w64 GCC (-std=c++17 -O2 -Wall -Wextra -Werror) ...
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"%ROOT%src" "%ROOT%src\main.cpp" -o "%OUT_EXE%" -lkernel32
if errorlevel 1 exit /b 1
echo [Quma-XeLP] Build complete: %OUT_EXE%
exit /b 0
