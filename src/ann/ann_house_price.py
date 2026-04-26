from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


print("程序开始运行 ann_house_price.py")

# ====================== 路径设置 ======================
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "house_data"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

print("项目根目录：", ROOT)
print("房价数据目录：", DATA_DIR)

# ====================== 查找数据文件 ======================
if not DATA_DIR.exists():
    raise FileNotFoundError(f"没有找到数据文件夹：{DATA_DIR}")

data_path = None

preferred_files = [
    DATA_DIR / "house_data.csv",
    DATA_DIR / "house_data.xlsx",
    DATA_DIR / "house_data.xls",
]

for file in preferred_files:
    if file.exists():
        data_path = file
        break

if data_path is None:
    for file in DATA_DIR.iterdir():
        if file.suffix.lower() in [".csv", ".xlsx", ".xls"]:
            data_path = file
            break

if data_path is None:
    raise FileNotFoundError(f"在 {DATA_DIR} 下没有找到 csv / xlsx / xls 数据文件")

print("读取数据文件：", data_path)

# ====================== 读取数据 ======================
if data_path.suffix.lower() == ".csv":
    df = pd.read_csv(data_path)
else:
    df = pd.read_excel(data_path)

print("原始数据形状：", df.shape)
print("数据列名：", list(df.columns))

# ====================== 自动寻找目标列 ======================
possible_targets = [
    "price", "Price", "PRICE",
    "SalePrice", "saleprice",
    "MEDV", "target",
    "房价", "价格", "总价"
]

target_col = None
for col in possible_targets:
    if col in df.columns:
        target_col = col
        break

if target_col is None:
    target_col = df.columns[-1]

print("预测目标列：", target_col)

# ====================== 数据清洗 ======================
df = df.dropna(how="all")
df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
df = df.dropna(subset=[target_col])

X = df.drop(columns=[target_col])
y = df[target_col]

# 自动区分数值特征和类别特征
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

print("数值特征：", numeric_features)
print("类别特征：", categorical_features)

# ====================== 特征预处理 ======================
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# ====================== ANN 回归模型 ======================
# 这里加大网络、增加迭代次数，并启用 early_stopping
ann_model = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=2000,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=50,
)

# 先做 X 的预处理 + ANN
base_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("ann", ann_model),
    ]
)

# 再对 y 做标准化（这个对回归 ANN 很重要）
model = TransformedTargetRegressor(
    regressor=base_model,
    transformer=StandardScaler()
)

# ====================== 划分数据集 ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("训练集数量：", X_train.shape[0])
print("测试集数量：", X_test.shape[0])

# ====================== 训练模型 ======================
print("\n开始训练 ANN 房价预测模型...")
model.fit(X_train, y_train)
print("训练完成！")

# ====================== 预测 ======================
y_pred = model.predict(X_test)

# ====================== 评价指标 ======================
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

print("\n========== ANN 房价预测结果 ==========")
print(f"R2（可作为回归准确率参考）：{r2:.4f}")
print(f"MSE 均方误差：{mse:.4f}")
print(f"RMSE 均方根误差：{rmse:.4f}")
print(f"MAE 平均绝对误差：{mae:.4f}")

# ====================== 绘制 Loss 曲线 ======================
# 因为现在 model 是 TransformedTargetRegressor，所以要这样取 loss_curve_
loss_curve = model.regressor_.named_steps["ann"].loss_curve_

plt.figure(figsize=(8, 5))
plt.plot(loss_curve, linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ANN House Price Prediction Loss Curve")
plt.grid(True)

loss_path = RESULT_DIR / "ann_house_price_loss_curve.png"
plt.savefig(loss_path, dpi=300, bbox_inches="tight")
print("Loss 曲线已保存到：", loss_path)
plt.show()

# ====================== 绘制真实值 vs 预测值 ======================
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.7)

min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot([min_value, max_value], [min_value, max_value], linestyle="--")

plt.xlabel("True Price")
plt.ylabel("Predicted Price")
plt.title(f"True Price vs Predicted Price (R2={r2:.4f})")
plt.grid(True)

pred_path = RESULT_DIR / "ann_house_price_prediction.png"
plt.savefig(pred_path, dpi=300, bbox_inches="tight")
print("预测效果图已保存到：", pred_path)
plt.show()

print("\n程序运行结束。")