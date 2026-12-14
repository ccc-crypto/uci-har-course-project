# UCI HAR 智能手机人体活动识别实验

使用官方按受试者划分的训练集和测试集，比较加速度计特征、陀螺仪特征和两者融合对六类活动识别的影响。实验包含逻辑回归、随机森林和 PCA 对照。

## 运行

建议使用隔离的 Python 3.13 环境。进入工程目录后运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
```

脚本默认将 [UCI 官方数据](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 下载到 `data/uci-har.zip`。如果已下载官方压缩包，可以用 `--archive` 指定本地文件，无需解压：

```powershell
.\.venv\Scripts\python.exe experiment.py --archive 'D:\data\UCI HAR Dataset.zip'
```

模型配置固定。E1、E2、E3 分别用加速度计、陀螺仪和融合特征训练逻辑回归，E4 用融合特征训练随机森林，E5 在融合特征上加入 PCA 后训练逻辑回归。PCA 保留至少 95% 的训练集方差。

程序会核对原始数据维数、无穷或缺失值、活动标签及受试者划分。`results/summary.json` 记录环境版本、数据压缩包 SHA-256、特征数量、逐类指标和混淆矩阵，`results/predictions.csv` 记录每个测试窗口的五组预测。结果目录还包括特征分布图、相关系数图和混淆矩阵图。

数据来源为 UCI Machine Learning Repository，DOI `10.24432/C54S4K`，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。代码采用 MIT 许可证。公开工程仅包含代码、依赖说明和运行说明。
