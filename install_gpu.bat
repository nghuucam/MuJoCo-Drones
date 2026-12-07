@echo off
echo [1/3] Dang go ban PyTorch CPU cu (neu co)...
pip uninstall torch torchvision torchaudio -y

echo [2/3] Dang tai PyTorch GPU (CUDA 12.8 - tuong thich Driver CUDA 12.8/12.9)...
pip install torch --index-url https://download.pytorch.org/whl/cu128

echo [3/3] Dang cai dat du an MuJoCo-Drones va cac thu vien con lai...
pip install -e .

echo ============================================================
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
echo ============================================================
