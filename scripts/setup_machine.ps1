# Setup do ambiente de treino em OUTRA máquina (Windows).
# Pré-requisitos: Python 3.12+ instalado e driver NVIDIA recente.
# Uso (a partir da raiz do repositório copiado):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_machine.ps1

$ErrorActionPreference = "Stop"

Write-Host "== 1/4 Verificando GPU/NVIDIA =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if ($LASTEXITCODE -ne 0) { Write-Warning "nvidia-smi falhou — instale o driver NVIDIA antes de continuar." }

Write-Host "== 2/4 Criando venv =="
python -m venv .venv

Write-Host "== 3/4 Instalando torch (cu128) + dependências =="
# ATENÇÃO: cu128 cobre RTX 50xx (Blackwell/sm_120), Ada e Hopper.
# GPU mais antiga (< Turing sm_75)? Confira a wheel certa em https://pytorch.org
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "== 4/4 Validando CUDA =="
& .\.venv\Scripts\python.exe -c "import torch; ok=torch.cuda.is_available(); print('CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'nenhuma GPU visível')"

Write-Host ""
Write-Host "Setup concluído. Smoke test:"
Write-Host "  .\.venv\Scripts\python.exe scripts\train.py --preset mini --max_steps 150"