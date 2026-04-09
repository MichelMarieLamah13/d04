@echo off
setlocal enabledelayedexpansion

REM Initialize conda for batch usage
call conda activate pca

REM configs/train_celeba_hp.yaml
set config=configs/train_celeba_hq.yaml

python train_celeba_hq.py with cfg=%config% > runs\train_celeba_hq.log 2>&1

conda deactivate
endlocal