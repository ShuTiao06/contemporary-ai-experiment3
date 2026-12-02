"""实验三入口：训练两组 CNN 并保存评估结果。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from train import main

if __name__ == "__main__":
    main()
