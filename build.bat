@echo off
setlocal

REM ============================================================================
REM Quma build script
REM
REM ROCm / AMD HIP SDK location, in order of precedence:
REM   1. ROCM_PATH environment variable
REM   2. ROCM_ROOT environment variable
REM   3. HIP_PATH environment variable (AMD HIP SDK 6.x on Windows)
REM   4. The default path below
REM Optional: set QUMA_ARCHS="--offload-arch=gfx1036" to build a subset of targets.
REM The Windows SDK bin directory is detected automatically (newest version).
REM ============================================================================

set "ROCM_PATH_DEFAULT=D:\rwkv_lightning\rocm"

if not defined ROCM_PATH if defined ROCM_ROOT set "ROCM_PATH=%ROCM_ROOT%"
if not defined ROCM_PATH if defined HIP_PATH set "ROCM_PATH=%HIP_PATH%"
if not defined ROCM_PATH set "ROCM_PATH=%ROCM_PATH_DEFAULT%"

REM Remove optional trailing backslash from HIP_PATH
if "%ROCM_PATH:~-1%"=="\" set "ROCM_PATH=%ROCM_PATH:~0,-1%"

set "CLANG_BIN="
if exist "%ROCM_PATH%\lib\llvm\bin\clang++.exe" set "CLANG_BIN=%ROCM_PATH%\lib\llvm\bin"
if not defined CLANG_BIN if exist "%ROCM_PATH%\bin\clang++.exe" set "CLANG_BIN=%ROCM_PATH%\bin"
if not defined CLANG_BIN (
    echo [Quma] ERROR: clang++ not found under "%ROCM_PATH%".
    echo [Quma]        Set ROCM_PATH or HIP_PATH to your ROCm / AMD HIP SDK install directory, e.g.:
    echo [Quma]            set ROCM_PATH=C:\Program Files\AMD\ROCm\6.4
    exit /b 1
)

set "BITCODE_DIR="
if exist "%ROCM_PATH%\lib\llvm\amdgcn\bitcode" set "BITCODE_DIR=%ROCM_PATH%\lib\llvm\amdgcn\bitcode"
if not defined BITCODE_DIR if exist "%ROCM_PATH%\amdgcn\bitcode" set "BITCODE_DIR=%ROCM_PATH%\amdgcn\bitcode"
if not defined BITCODE_DIR if exist "%ROCM_PATH%\lib\amdgcn\bitcode" set "BITCODE_DIR=%ROCM_PATH%\lib\amdgcn\bitcode"
if not defined BITCODE_DIR (
    echo [Quma] ERROR: device library bitcode not found under "%ROCM_PATH%".
    echo [Quma]        Make sure ROCM_PATH / HIP_PATH points to a full ROCm / HIP SDK install.
    exit /b 1
)

set "KITSDIR=%ProgramFiles(x86)%\Windows Kits\10\bin"
if not exist "%KITSDIR%" (
    echo [Quma] ERROR: Windows Kits not found under "%KITSDIR%".
    echo [Quma]        Install the Windows 10/11 SDK.
    exit /b 1
)
set "KITSVER="
for /f "delims=" %%D in ('dir /b /ad /on "%KITSDIR%" 2^>nul') do (
    if exist "%KITSDIR%\%%D\x64" set "KITSVER=%%D"
)
if not defined KITSVER (
    echo [Quma] ERROR: no Windows Kits version with an x64 bin directory.
    echo [Quma]        Install the Windows 10/11 SDK.
    exit /b 1
)

set "PATH=%CLANG_BIN%;%ROCM_PATH%\bin;%KITSDIR%\%KITSVER%\x64;%PATH%"
if defined QUMA_ARCHS (
    set "ARCHS=%QUMA_ARCHS%"
) else (
    set "ARCHS=--offload-arch=gfx1036 --offload-arch=gfx1103 --offload-arch=gfx1150 --offload-arch=gfx1151 --offload-arch=gfx1152"
)
set "HIP_FLAGS=-x hip -O3 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Wno-unused-value %ARCHS% --rocm-path="%ROCM_PATH%" --rocm-device-lib-path="%BITCODE_DIR%" -I "%ROCM_PATH%\include" -L "%ROCM_PATH%\lib" -lamdhip64"

echo [Quma] ROCm/HIP: %ROCM_PATH%
echo [Quma] Windows Kits: %KITSVER%
echo [Quma] Targets: %ARCHS%
echo [Quma] Building quma-cli.exe ...
clang++ %HIP_FLAGS% -o "%~dp0engine\quma-cli.exe" "%~dp0engine\quma_engine.cu"
if errorlevel 1 exit /b 1

echo [Quma] Building quma_engine.dll ...
clang++ -shared %HIP_FLAGS% -o "%~dp0engine\quma_engine.dll" "%~dp0engine\quma_engine_dll.cu"
if errorlevel 1 exit /b 1

echo [Quma] Build complete!
