@echo off
setlocal
cd /d "%~dp0"
title Compilar Lasda Rust

rem Uso: compilar.bat          -> compila en modo release
rem      compilar.bat test     -> ejecuta antes las pruebas
rem      compilar.bat run      -> compila y abre el programa

where cargo >nul 2>nul
if errorlevel 1 (
    echo No se encontro cargo. Instala Rust desde https://rustup.rs ^(version 1.88 o superior^)
    echo las "Build Tools for Visual Studio" con "Desarrollo para escritorio con C++" y LLVM ^(libclang^).
    goto :fail
)

rem Entorno de Visual C++ (INCLUDE/LIB): sin el, clang no encuentra stddef.h al generar enlaces.
if defined INCLUDE goto :vcok
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :novs
set "VSPATH="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH goto :novs
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto :novs
goto :vcok
:novs
echo No se encontro Visual Studio / Build Tools con "Desarrollo para escritorio con C++".
echo Instalalos con: winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
goto :fail
:vcok

rem ocr-rs (PaddleOCR/MNN) genera sus enlaces con bindgen, que necesita libclang (LLVM).
if not defined LIBCLANG_PATH (
    if exist "%ProgramFiles%\LLVM\bin\libclang.dll" set "LIBCLANG_PATH=%ProgramFiles%\LLVM\bin"
)
if not defined LIBCLANG_PATH (
    if exist "%ProgramFiles(x86)%\LLVM\bin\libclang.dll" set "LIBCLANG_PATH=%ProgramFiles(x86)%\LLVM\bin"
)
if not defined LIBCLANG_PATH (
    echo No se encontro libclang ^(LLVM^), necesario para compilar ocr-rs.
    echo Instala LLVM desde https://github.com/llvm/llvm-project/releases
    echo y vuelve a ejecutar este archivo.
    goto :fail
)
echo libclang: %LIBCLANG_PATH%

rem Cabeceras propias de clang (stddef.h, etc.) para bindgen, por si libclang no las localiza solo.
if defined BINDGEN_EXTRA_CLANG_ARGS goto :clangok
set "CLANGRES="
for /d %%d in ("%LIBCLANG_PATH%\..\lib\clang\*") do if exist "%%~fd\include\stddef.h" set "CLANGRES=%%~fd\include"
if not defined CLANGRES goto :clangok
set "CLANGRES=%CLANGRES:\=/%"
set BINDGEN_EXTRA_CLANG_ARGS=-isystem "%CLANGRES%"
:clangok

if /i "%~1"=="test" (
    echo === Pruebas ===
    cargo test --locked --bin lasda-rust
    if errorlevel 1 goto :fail
)

echo === Compilando ^(release^) ===
echo La primera vez tarda varios minutos.
cargo build --release --locked --bins
if errorlevel 1 goto :fail

if not exist dist mkdir dist
copy /y "target\release\lasda-rust.exe" "dist\Lasda-Rust.exe" >nul
copy /y "target\release\lasda-oneocr.exe" "dist\lasda-oneocr.exe" >nul
copy /y "LICENSE-oneocr-rs.txt" "dist\LICENSE-oneocr-rs.txt" >nul
if errorlevel 1 goto :fail
if exist "models" xcopy /e /i /y /q "models" "dist\models" >nul
if not exist "dist\models" mkdir "dist\models"
if not exist "dist\models\hayai-ocr" mkdir "dist\models\hayai-ocr"

echo.
echo Listo: %CD%\dist\Lasda-Rust.exe
echo Modelos: copia comictextdetector.pt.onnx y manga-ocr a dist\models,
echo y para Hayai OCR config.json, model.safetensors y tokenizer.json a dist\models\hayai-ocr.

if /i "%~1"=="run" start "" "dist\Lasda-Rust.exe"
pause
exit /b 0

:fail
echo.
echo La compilacion fallo. Revisa el mensaje de arriba.
pause
exit /b 1
