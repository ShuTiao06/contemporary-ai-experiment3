# 当代人工智能实验三：图像分类

使用自定义六层 CNN 在 CIFAR-10 上从头训练，比较有、无随机裁剪和水平翻转两种设置。

## 运行

需要 Python 3.10、PyTorch 2.5.1、torchvision 0.20.1、NumPy 和 Matplotlib。进入本目录后安装依赖：

```bash
python -m pip install -r requirements.txt
```

实际训练使用 NVIDIA GeForce RTX 4070 Laptop GPU，PyTorch 2.5.1+cu121。有 NVIDIA 显卡时，可先安装对应版本，再安装其余依赖：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy>=1.24,<3" "matplotlib>=3.7,<4"
```

重新训练两组模型：

```bash
python experiment3.py --data data --output runs_reproduced --epochs 30 --batch-size 256 --seed 42
```

首次运行自动下载 CIFAR-10，约 163 MiB。若官网下载较慢，可将官方 `cifar-10-python.tar.gz` 放到 `data/` 后重试，torchvision 会校验文件。程序自动使用 CUDA，也可以加 `--device cpu`。数据集和本地环境没有上传到仓库。

独立评估仓库保存的最佳权重：

```bash
python code/evaluate.py --data data --checkpoint runs/augmented/best.pt
python code/evaluate.py --data data --checkpoint runs/baseline/best.pt
```

重新生成图表：

```bash
python code/plot_results.py --runs runs --output figures
```

评估脚本会输出总准确率和每类准确率，并检查逐张预测是否与归档结果相同。对新训练结果绘图时，改用 `--runs runs_reproduced --output figures_reproduced`。

## 实现接口

- `experiment3.py`：训练入口，默认比较两组实验；用 `--experiment baseline` 或 `--experiment augmented` 可单独运行一组。
- `code/model.py`：`SmallCNN`，三组双卷积、最大池化和全连接分类器，共 814,570 个参数。
- `code/train.py`：分层划分、归一化、批量数据增强、训练、验证、测试、最佳权重保存及 Grad-CAM。
- `code/evaluate.py`：独立载入权重，计算测试指标并复核归档预测。
- `code/plot_results.py`：读取日志和预测结果，绘制曲线、混淆矩阵、错例与热图。

## 实验约定

- 从官方 50,000 张训练图中，每类划出 4,500 张训练、500 张验证；测试集保留官方 10,000 张，每类 1,000 张。划分索引保存在 `runs/split_indices.npz`。
- 均值、标准差只由 45,000 张训练图计算。增强组先补 4 个零像素，随机裁出 32×32，再以 0.5 概率水平翻转；验证、测试不增强。
- 两组使用同一划分、模型初始权重、逐轮打乱顺序和优化设置，只改变数据增强。训练 30 轮，batch size 为 256；AdamW 初始学习率 0.001，权重衰减 0.0005；余弦调度最低学习率 0.00001。
- 每轮按验证准确率保存最佳权重，并列时保留较早轮次。两组均训练结束后再测试；主模型按验证准确率选择。没有使用预训练权重。
- 训练准确率是在训练模式下逐批累计的，包含 Dropout，增强组还包含随机增强；验证使用轮末权重和评估模式，因此两者计算条件不同。
- 固定种子 42，启用确定性算法，关闭 cuDNN benchmark。不同硬件、库版本仍可能产生数值差异。
- 混淆矩阵行是真实类别，列是预测类别。“每类准确率”指该真实类别中预测正确的比例，即召回率。
- Grad-CAM 针对预测类别，在最后卷积激活上求梯度。错例按测试顺序选择最早出现的 8 种不同“真实类别 → 预测类别”组合；样本编号为从 0 开始的测试集索引。

## 实验结果

| 设置 | 最佳轮次 | 验证准确率 | 测试准确率 | 正确数 / 总数 |
| --- | ---: | ---: | ---: | ---: |
| 基线 CNN | 28 | 85.16% | 84.48% | 8,448 / 10,000 |
| 增强 CNN | 28 | 88.24% | 87.96% | 8,796 / 10,000 |

增强组提高 3.48 个百分点，测试错误从 1,552 张减少至 1,204 张。以上为种子 42 的单次结果，尚未做多种子重复实验。

![训练曲线](figures/training_curves.png)

![混淆矩阵](figures/confusion_matrix.png)

## 输出文件

- `runs/baseline/`、`runs/augmented/`：`best.pt`、`config.json`、`history.csv`、`metrics.json`、`confusion_matrix.csv`、`predictions.npz`。
- `runs/summary.json`：两组指标与按验证集选择的主模型。
- `runs/augmented/examples.npz`：原图、样本索引、置信度与 Grad-CAM。
- `runs/training_stdout.log`：实际训练控制台日志。
- `figures/`：训练曲线、混淆矩阵、错例、热图与每类准确率 CSV。

实验报告单独以五页 PDF 提交，首页附本仓库链接。

## 参考

1. [CIFAR-10 官方数据集](https://www.cs.toronto.edu/~kriz/cifar.html)
2. [PyTorch 复现说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)
3. [Grad-CAM，ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
