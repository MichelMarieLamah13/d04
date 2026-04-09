@echo off
setlocal enabledelayedexpansion

REM Initialize conda for batch usage
call conda activate pca

REM configs/train_edges2shoes.yaml
set config=configs/train_edges2shoes_v1.yaml

python train_edges2shoes_v1.py with cfg=%config% > runs\train_edges2shoes_v1.log 2>&1

conda deactivate
endlocal