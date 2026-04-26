from pathlib import Path
import sys
import joblib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 titanic_train.py")


# ====================== 路径设置 ======================
# 当前文件位置：src/ann/titanic_train.py
# parents[0] = ann
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import load_and_clean_titanic_train_test


DATA_DIR = ROOT / "data" / "titanic"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "ann_titanic_model.pkl"
HISTORY_PATH = MODEL_DIR / "ann_titanic_history.pkl"


print("项目根目录：", ROOT)
print("Titanic 数据目录：", DATA_DIR)


# ====================== 读取并清洗 Titanic 数据 ======================
X_all, y_all, X_test_file, y_test_file, clean_info = load_and_clean_titanic_train_test(DATA_DIR)

print("\n========== Titanic 数据清洗结果 ==========")
print("训练集 X 形状：", X_all.shape)
print("训练集 y 形状：", y_all.shape)
print("测试集 X 形状：", X_test_file.shape)

if y_test_file is not None:
    print("测试集 y 形状：", y_test_file.shape)
else:
    print("测试集没有标签列，只能输出预测结果。")

print("训练集标签列：", clean_info["train_label_col"])
print("测试集标签列：", clean_info["test_label_col"])
print("删除的常数列：", clean_info["constant_cols"])
print("最终特征列：", clean_info["feature_columns"])


# ====================== 区分数值特征和类别特征 ======================
numeric_features = X_all.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X_all.select_dtypes(
    exclude=["int64", "float64", "int32", "float32"]
).columns.tolist()

print("\n数值特征：", numeric_features)
print("类别特征：", categorical_features)


# ====================== OneHotEncoder 兼容不同 sklearn 版本 ======================
def make_onehot_encoder():
    """
    新版 sklearn 使用 sparse_output=False，
    旧版 sklearn 使用 sparse=False。
    这样写可以避免版本不兼容。
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# ====================== 数据预处理 ======================
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot_encoder()),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


# ====================== ANN 分类模型 ======================
ann_model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=1000,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=30,
)


model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("ann", ann_model),
    ]
)


# ====================== 划分训练集和验证集 ======================
# stratify 可以保持生还/未生还比例一致
stratify_y = y_all if y_all.value_counts().min() >= 2 else None

X_train, X_val, y_train, y_val = train_test_split(
    X_all,
    y_all,
    test_size=0.2,
    random_state=42,
    stratify=stratify_y,
)

print("\n训练集数量：", X_train.shape[0])
print("验证集数量：", X_val.shape[0])


# ====================== 训练 ANN 模型 ======================
print("\n开始训练 ANN Titanic 分类模型...")

model.fit(X_train, y_train)

print("训练完成！")


# ====================== 验证集预测与评价 ======================
y_val_pred = model.predict(X_val)

val_acc = accuracy_score(y_val, y_val_pred)

print("\n========== ANN Titanic 验证结果 ==========")
print(f"验证集准确率：{val_acc:.4f}")

print("\n分类报告：")
print(classification_report(y_val, y_val_pred, zero_division=0))

print("混淆矩阵：")
print(confusion_matrix(y_val, y_val_pred))


# ====================== 保存模型和清洗信息 ======================
model_package = {
    "model": model,
    "clean_info": clean_info,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "val_accuracy": val_acc,
}

joblib.dump(model_package, MODEL_PATH)

print("\n模型和清洗信息已保存到：", MODEL_PATH)


# ====================== 保存训练历史 ======================
ann = model.named_steps["ann"]

loss_curve = ann.loss_curve_

# early_stopping=True 时会有 validation_scores_
if hasattr(ann, "validation_scores_") and ann.validation_scores_ is not None:
    validation_scores = ann.validation_scores_
else:
    validation_scores = []

history = {
    "loss_curve": loss_curve,
    "validation_scores": validation_scores,
    "val_accuracy": val_acc,
}

joblib.dump(history, HISTORY_PATH)

print("训练历史已保存到：", HISTORY_PATH)


# ====================== 绘制 Loss 曲线 ======================
plt.figure(figsize=(8, 5))
plt.plot(loss_curve, linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ANN Titanic Training Loss Curve")
plt.grid(True)

loss_path = RESULT_DIR / "ann_titanic_loss_curve.png"
plt.savefig(loss_path, dpi=300, bbox_inches="tight")
print("Loss 曲线已保存到：", loss_path)

plt.show()


# ====================== 绘制 Accuracy 曲线 ======================
if len(validation_scores) > 0:
    plt.figure(figsize=(8, 5))
    plt.plot(validation_scores, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("ANN Titanic Validation Accuracy Curve")
    plt.grid(True)

    acc_path = RESULT_DIR / "ann_titanic_accuracy_curve.png"
    plt.savefig(acc_path, dpi=300, bbox_inches="tight")
    print("准确率曲线已保存到：", acc_path)

    plt.show()
else:
    print("没有 validation_scores_，因此未绘制准确率曲线。")


print("\n程序运行结束。")