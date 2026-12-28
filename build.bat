@echo off
setlocal

REM ============================================================================
REM Quma build script
REM
REM ROCm location, in order of precedence:
REM   1. ROCM_PATH environment variable
REM   2. ROCM_ROOT environment variable
REM   3. The default path below
REM The Windows SDK bin directory is detected automatically (newest version).
REM ============================================================================

set "ROCM_PATH_DEFAULT=D:\rwkv_lightning\rocm"

if not defined ROCM_PATH if defined ROCM_ROOT set "ROCM_PATH=%ROCM_ROOT%"
if not defined ROCM_PATH set "ROCM_PATH=%ROCM_PATH_DEFAULT%"

if not exist "%ROCM_PATH%\lib\llvm\bin\clang++.exe" (
    echo [Quma] ERROR: clang++ not found under "%ROCM_PATH%".
    echo [Quma]        Set ROCM_PATH to your ROCm install directory, e.g.:
    echo [Quma]            set ROCM_PATH=C:\path\to\rocm
    exit /b 1
)
if not exist "%ROCM_PATH%\lib\llvm\amdgcn\bitcode" (
    echo [Quma] ERROR: device library not found under "%ROCM_PATH%".
    echo [Quma]        Make sure ROCM_PATH points to a full ROCm SDK install.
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

set "PATH=%ROCM_PATH%\lib\llvm\bin;%ROCM_PATH%\bin;%KITSDIR%\%KITSVER%\x64;%PATH%"
set "ARCHS=--offload-arch=gfx1103 --offload-arch=gfx1150 --offload-arch=gfx1151 --offload-arch=gfx1152"
set "HIP_FLAGS=-x hip -O3 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Wno-unused-value %ARCHS% --rocm-path="%ROCM_PATH%" --rocm-device-lib-path="%ROCM_PATH%\lib\llvm\amdgcn\bitcode" -I "%ROCM_PATH%\include" -L "%ROCM_PATH%\lib" -lamdhip64"

echo [Quma] ROCm: %ROCM_PATH%
echo [Quma] Windows Kits: %KITSVER%
echo [Quma] Building quma-cli.exe for gfx1103 / gfx1150 / gfx1151 / gfx1152 ...
clang++ %HIP_FLAGS% -o "%~dp0engine\quma-cli.exe" "%~dp0engine\quma_engine.cu"
if errorlevel 1 exit /b 1

echo [Quma] Building quma_engine.dll for gfx1103 / gfx1150 / gfx1151 / gfx1152 ...
clang++ -shared %HIP_FLAGS% -o "%~dp0engine\quma_engine.dll" "%~dp0engine\quma_engine_dll.cu"
if errorlevel 1 exit /b 1

echo [Quma] Build complete!
