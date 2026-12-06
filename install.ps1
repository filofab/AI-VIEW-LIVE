# Crea .venv e installa tutto per AI VIEW LIVE.
# Uso:  powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.14 -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# 1) PyTorch con CUDA 13 (RTX serie 30/40/50, driver >= 580)
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2) Il resto da PyPI
& $py -m pip install -r requirements.txt

# 3) open-image-models senza dipendenze: richiede opencv-python-headless,
#    che andrebbe in conflitto con opencv-python (serve per le finestre live).
& $py -m pip install --no-deps open-image-models

& $py -c "import torch, cv2, onnxruntime as ort; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available()); print('opencv', cv2.__version__); print('onnxruntime', ort.__version__, ort.get_available_providers())"
