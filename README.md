# 机器学习与项目实践作业工程

**学号姓名：** 202493025 马美萱  
**项目内容：** KNN、SVM、逻辑回归、最小二乘、梯度下降、ANN 等机器学习实验整合

---

## 项目简介

本项目是《机器学习与项目实践》课程作业的工程化整理版本，主要完成了三个方向的实验：

- Titanic 生存预测
- 房价回归预测
- CIFAR10 图像分类

项目将多个算法统一整理到同一个工程中，并通过 `main.py` 提供统一运行入口，方便直接运行和管理不同实验。

> 说明：由于数据集、模型文件和缓存文件较大，本仓库仅上传代码和 README。运行时需要按照项目结构自行放入 `data/` 数据文件夹。

---

## 项目结构

```text
202493025马美萱/
├─ data/                 # 数据集，本仓库未上传
│  ├─ cifar10_images/
│  ├─ house_data/
│  ├─ mnist_split/
│  └─ titanic/
├─ models/               # 保存训练好的模型，本仓库未上传
├─ results/              # 保存实验结果和图片，本仓库未上传
├─ src/
│  ├─ ann/               # ANN 相关实验
│  ├─ knn/               # KNN 相关实验
│  ├─ logistic/          # 逻辑回归
│  ├─ regression/        # 最小二乘和梯度下降
│  ├─ svm/               # SVM
│  └─ utils/             # 数据清洗和图片读取工具
├─ main.py               # 统一运行入口
└─ README.md
```

---

## 运行环境

建议使用 Anaconda 创建独立环境：

```bash
conda create -n ml_homework python=3.11 -y
conda activate ml_homework
conda install numpy pandas scikit-learn matplotlib pillow joblib openpyxl -y
```

如果运行 HOG + KNN CIFAR10 代码，还需要安装：

```bash
conda install scikit-image -y
```

---

## 运行方式

在项目根目录运行：

```bash
python main.py
```

程序会显示统一菜单：

```text
1. SVM 训练 Titanic
2. SVM 测试 Titanic
3. 逻辑回归 Titanic
4. KNN Titanic
5. 最小二乘 房价预测
6. 梯度下降 房价预测
7. ANN 房价预测
8. ANN Titanic 训练
9. ANN Titanic 测试
10. ANN CIFAR10 训练
11. ANN CIFAR10 测试
0. 退出
```

输入对应编号即可运行实验。

其中 ANN Titanic 和 ANN CIFAR10 需要先训练，再测试：

```text
8 → 9
10 → 11
```

---

## 本次 ANN 作业完成情况

### 1. ANN 房价预测

文件：

```text
src/ann/ann_house_price.py
```

实现内容：

- 使用 ANN 完成房价回归预测
- 自动读取 `data/house_data/house_data.csv`
- 对输入特征进行标准化
- 对目标值房价进行标准化，提高回归稳定性
- 输出 R²、MSE、RMSE、MAE
- 保存 loss 曲线和预测效果图

结果示例：

```text
R² 约为 0.94 - 0.96
```

---

### 2. ANN Titanic 生存预测

文件：

```text
src/ann/titanic_train.py
src/ann/titanic_test.py
```

实现内容：

- 训练和测试分离
- 训练后保存模型
- 测试时加载模型进行预测
- 输出准确率、分类报告和混淆矩阵
- 保存 loss 曲线和 accuracy 曲线

结果示例：

```text
验证集准确率约为 0.78 - 0.79
```

---

### 3. ANN CIFAR10 图像分类

文件：

```text
src/ann/cifar10_train.py
src/ann/cifar10_test.py
```

实现内容：

- 使用 ANN 实现 CIFAR10 十分类任务
- 训练后保存模型
- 测试时加载模型进行预测
- 输出准确率、分类报告和混淆矩阵
- 保存 loss 曲线和 accuracy 曲线

结果示例：

```text
验证集准确率约为 0.42 - 0.44
```

---

## 其他实验模块

| 模块 | 文件 | 内容 |
|---|---|---|
| KNN Titanic | `src/knn/knn_titanic.py` | 手写 KNN、遍历 k 值、KD-tree 最近邻分类 |
| HOG + KNN CIFAR10 | `src/knn/hog_knn_cifar10.py` | 提取 HOG 和原始灰度像素特征，并使用 KNN 分类 |
| SVM Titanic | `src/svm/svm_titanic_train.py`、`src/svm/svm_titanic_test.py` | 训练和测试 SVM 分类模型 |
| 逻辑回归 Titanic | `src/logistic/logistics_regression_new.py` | sklearn 逻辑回归与手写 Mini-batch 逻辑回归 |
| 最小二乘房价预测 | `src/regression/ls.py` | 使用最小二乘法进行房价预测 |
| 梯度下降房价预测 | `src/regression/gd.py` | BGD、SGD、Mini-batch GD 对比 |

---

## 实验结果示例

| 任务 | 方法 | 结果示例 |
|---|---|---|
| 房价预测 | ANN | R² 约 0.94 - 0.96 |
| 房价预测 | 最小二乘 | R² 约 0.9631 |
| 房价预测 | 梯度下降 | R² 约 0.96 |
| Titanic 生存预测 | ANN | 准确率约 0.78 |
| Titanic 生存预测 | 逻辑回归 | 准确率约 0.7672 |
| CIFAR10 图像分类 | ANN | 验证准确率约 0.42 |
| CIFAR10 图像分类 | HOG + KNN | 准确率约 0.39 |
| CIFAR10 图像分类 | 原始灰度像素 + KNN | 准确率约 0.26 |

---

## 工程优化

为了避免重复代码，本项目将公共处理逻辑整理到了 `utils` 文件夹中。

### 数据清洗工具

文件：

```text
src/utils/data_cleaning.py
```

主要功能：

- 自动读取 Titanic train/test 数据
- 自动识别标签列 `Survived` 或 `2urvived`
- 删除无意义列，如 `PassengerId`、`Name`、`Ticket`、`Cabin`
- 删除 `zero`、`zero.1` 等常数列
- 保证训练集和测试集特征列一致
- 为 KNN、SVM、逻辑回归、ANN 等模型提供统一数据清洗接口
- 读取和处理 house_data 房价回归数据

### 图像读取工具

文件：

```text
src/utils/image_loader.py
```

主要功能：

- 读取 CIFAR10 图片路径和标签
- 读取 RGB 图片并转换为 ANN 输入
- 读取灰度图片并转换为 KNN 输入
- 提取 HOG 特征
- 提取原始像素特征
- 保存和读取缓存，减少重复计算

---

## 注意事项

1. Titanic 和 CIFAR10 的 ANN 测试任务需要先运行训练任务。
2. 如果没有模型文件，请先运行对应的 train 文件。
3. CIFAR10 图片数量较多，首次运行会生成缓存，之后运行速度会更快。
4. 本仓库未上传 `data/`、`models/` 和 `results/` 文件夹。
5. 如果出现 `No module named skimage`，说明当前环境缺少 `scikit-image`，可以使用以下命令安装：

```bash
conda install scikit-image -y
```

---

## 项目总结

本项目完成了传统机器学习算法和 ANN 神经网络在表格分类、表格回归和图像分类任务上的应用。

通过统一 `main.py` 入口、统一数据清洗模块、统一图像读取模块和自动保存结果，本项目相比单个脚本式作业具有更清晰的结构，也更方便后续维护和扩展。

本项目加深了对以下内容的理解：

- 数据预处理对模型效果的重要性
- 训练集和测试集特征对齐的重要性
- 标准化和归一化对梯度下降的影响
- HOG 特征相比原始像素在传统图像分类中的优势
- ANN 在表格任务和图像任务中的表现差异
- 将多个机器学习实验整合成统一工程的基本方法

---

## 作者

```text
202493025 马美萱
机器学习与项目实践课程作业
```