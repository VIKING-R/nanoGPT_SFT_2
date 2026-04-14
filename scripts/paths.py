# scripts/paths.py
from pathlib import Path

# 项目根目录 
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

# 权重目录
WEIGHTS_DIR = PROJECT_ROOT / "weights"
PRETRAINED_WEIGHTS_DIR = WEIGHTS_DIR / "pretrained"
FINETUNED_WEIGHTS_DIR = WEIGHTS_DIR / "finetuned"

# 日志目录
LOGS_DIR = PROJECT_ROOT / "logs"
TRAIN_LOGS_DIR = LOGS_DIR / "train"
INFER_LOGS_DIR = LOGS_DIR / "infer"

# 源码目录
SOURCE_DIR = PROJECT_ROOT / "source"

# 存在性检查
for dir_path in [
    RAW_DIR, PROCESSED_DIR, SPLITS_DIR,
    PRETRAINED_WEIGHTS_DIR, FINETUNED_WEIGHTS_DIR,
    TRAIN_LOGS_DIR, INFER_LOGS_DIR
]:
    dir_path.mkdir(parents=True, exist_ok=True)