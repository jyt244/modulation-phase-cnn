# 相位偏差对数字调制识别的影响

用同一批 128 符号的复基带信号，比较普通一维 CNN、四角度增强、连续旋转增强、差分输入以及两种矩特征分类器。数据由程序生成，不依赖外部数据集。

## 运行

实测环境为 Windows、Python 3.10.22、NumPy 2.2.5、PyTorch 2.12.0.dev20260408+cu128、pandas 2.3.3、Matplotlib 3.10.9，显卡为 RTX 5070 Laptop GPU。按硬件选用兼容的 PyTorch 版本，程序也可选择 CPU。绘图需要宋体、Noto Sans CJK SC或微软雅黑（代码依次查找 SimSun、Noto Sans CJK SC、Microsoft YaHei）。

~~~bash
python -m pip install -r requirements.txt
python experiment.py
python multi.py
python check.py
python figures.py
~~~

每条命令都在项目根目录执行。复现实验会更新 results 中同名文件，可在副本中运行。只想核对表格和重画插图时，安装 numpy、pandas、matplotlib 后直接运行最后一条即可。不同硬件和库版本可能使训练结果有小幅差异。

## 如何核对

* experiment.py 生成训练、验证、测试集（种子 101、102、103），在相同训练集上用 17、42、73 三个种子重复训练四种网络。验证相位和测试相位分别使用 202、203。验证集决定保留轮次。单中心法只算一次，文件中的 17 仅用作记录标识。
* results/scores.csv 记录各信噪比的正确帧数和总帧数。zero 为零相位，uniform 为逐帧均匀随机初相，drift2 和 drift10 在相同随机初相上叠加每符号 2° 和 10° 的线性变化。每种条件共享同一批底层信号。每个网络每次测试 9600 帧，重复预测不能算成 28800 帧独立数据。
* results/validation.csv 保存验证准确率，confusion.csv 的行对应真实类别。angles.csv 是 12 dB 下的固定角度扫描。multi.py 在训练集上按类别和信噪比计算 24 个中心（centers.csv），不向分类器提供测试信噪比。multi.csv 保存计数，qpsk.csv 保存星座图所用的同一帧数据。
* 多中心法是分析初次结果后增加的对照。check.py 用新种子 104 和 204 生成 19200 帧复核两种矩特征分类器，结果见 check.csv，不涉及 CNN 重训。
* figures.py 用混淆矩阵核对 scores.csv，输出均值、训练间标准差及插图。曲线不含全部方法，完整数据见 CSV。

随机恒相位下，连续增强 CNN 三次合计判对 20651 次，平均准确率约 71.70%。多中心法判对 7123/9600 帧，约 74.20%。每符号相位递增 2° 时，两者分别为 71.70% 和 26.08%。这组仿真已假定符号同步，不能直接代表实际接收机。

## 参考与工具

- T. J. O’Shea, J. Corgan, T. C. Clancy. [Convolutional Radio Modulation Recognition Networks](https://arxiv.org/abs/1602.04105).
- L. Huang et al. [Data Augmentation for Deep Learning-based Radio Modulation Classification](https://arxiv.org/abs/1912.03026).
- 使用 OpenAI Codex 辅助实验设计、编程、运行及分析。上述文献提供方法背景，未使用其数据或实验数值。

