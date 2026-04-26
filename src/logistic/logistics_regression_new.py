from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 logistics_regression_new.py")


# ====================== 路径设置 ======================
# 当前文件：src/logistic/logistics_regression_new.py
# parents[0] = logistic
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import load_and_clean_titanic_train_test


DATA_DIR = ROOT / "data" / "titanic"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

LOSS_FIG_PATH = RESULT_DIR / "logistic_titanic_loss.png"
RESULT_TXT_PATH = RESULT_DIR / "logistic_titanic_result.txt"
PRED_PATH = RESULT_DIR / "logistic_titanic_predictions.csv"


# ====================== 数据编码与归一化 ======================
def prepare_logistic_features(X_train_raw, X_test_raw):
    """
    为逻辑回归准备特征。

    注意：
    Titanic 的基础清洗已经由 data_cleaning.py 完成：
    1. 识别 2urvived / Survived
    2. 删除 Passengerid / Name / Ticket / Cabin
    3. 删除 zero 常数列
    4. 对齐 train/test 原始特征列

    这里仅做逻辑回归需要的：
    1. 数值列缺失值填充
    2. 类别列 one-hot
    3. MinMax 归一化
    """

    X_train_raw = X_train_raw.copy()
    X_test_raw = X_test_raw.copy()

    numeric_cols = []
    categorical_cols = []

    for col in X_train_raw.columns:
        train_numeric = pd.to_numeric(X_train_raw[col], errors="coerce")

        # 如果这一列大部分值都能转成数值，就当作数值列
        valid_ratio = train_numeric.notna().mean()

        if valid_ratio >= 0.8:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    # 数值列：转数值，缺失值用训练集均值填充
    for col in numeric_cols:
        X_train_raw[col] = pd.to_numeric(X_train_raw[col], errors="coerce")
        X_test_raw[col] = pd.to_numeric(X_test_raw[col], errors="coerce")

        mean_value = X_train_raw[col].mean()

        if pd.isna(mean_value):
            mean_value = 0

        X_train_raw[col] = X_train_raw[col].fillna(mean_value)
        X_test_raw[col] = X_test_raw[col].fillna(mean_value)

    # 类别列：缺失值填 Unknown
    for col in categorical_cols:
        X_train_raw[col] = X_train_raw[col].fillna("Unknown")
        X_test_raw[col] = X_test_raw[col].fillna("Unknown")

    # one-hot 编码
    X_train_df = pd.get_dummies(X_train_raw)
    X_test_df = pd.get_dummies(X_test_raw)

    # 测试集严格对齐训练集 one-hot 后的列
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0)

    # 归一化
    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    info = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "encoded_columns": list(X_train_df.columns),
    }

    return X_train, X_test, scaler, info


# ====================== 手写逻辑回归 ======================
def sigmoid(z):
    """
    sigmoid 函数。
    加 clip 是为了避免 exp 溢出。
    """
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def compute_loss(y, y_hat, w, lam):
    """
    二分类交叉熵损失 + L2 正则。
    """
    m = len(y)
    eps = 1e-8

    ce_loss = -np.mean(
        y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps)
    )

    reg = (lam / (2 * m)) * np.sum(w ** 2)

    return ce_loss + reg


def mini_batch_logistic_regression(
    X,
    y,
    lr=0.08,
    epochs=400,
    batch_size=32,
    lam=0.05,
    random_state=42,
):
    """
    手写 Mini-batch Logistic Regression。
    """
    m, n = X.shape

    w = np.zeros(n)
    b = 0.0

    losses = []

    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        idx = rng.permutation(m)

        X_shuffled = X[idx]
        y_shuffled = y[idx]

        for i in range(0, m, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]

            z = X_batch @ w + b
            y_hat = sigmoid(z)

            dw = (X_batch.T @ (y_hat - y_batch)) / len(y_batch) + (lam / m) * w
            db = np.mean(y_hat - y_batch)

            w = w - lr * dw
            b = b - lr * db

        y_hat_all = sigmoid(X @ w + b)
        loss = compute_loss(y, y_hat_all, w, lam)

        losses.append(loss)

        if not np.isfinite(loss):
            raise ValueError("手写逻辑回归 loss 出现异常，请降低学习率。")

    return w, b, losses


def predict_handmade_logistic(X, w, b, threshold=0.5):
    """
    手写逻辑回归预测。
    """
    prob = sigmoid(X @ w + b)
    pred = (prob >= threshold).astype(int)

    return pred, prob


# ====================== 画图与结果保存 ======================
def plot_loss(losses, save_path):
    """
    绘制手写逻辑回归 loss 曲线。
    """
    plt.figure(figsize=(8, 5))

    plt.plot(losses, linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Mini-batch Logistic Regression Loss")
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print("Loss 曲线已保存到：", save_path)

    plt.show()


def print_and_save_report(
    y_test,
    y_pred_sklearn,
    y_pred_hand,
    acc_train_sklearn,
    acc_test_sklearn,
    acc_train_hand,
    acc_test_hand,
):
    """
    打印并保存结果。
    """
    sklearn_report = classification_report(y_test, y_pred_sklearn, zero_division=0)
    handmade_report = classification_report(y_test, y_pred_hand, zero_division=0)

    sklearn_cm = confusion_matrix(y_test, y_pred_sklearn)
    handmade_cm = confusion_matrix(y_test, y_pred_hand)

    print("\n========== sklearn LogisticRegression ==========")
    print(f"训练集准确率：{acc_train_sklearn:.4f}")
    print(f"测试集准确率：{acc_test_sklearn:.4f}")
    print("\n测试集分类报告：")
    print(sklearn_report)
    print("测试集混淆矩阵：")
    print(sklearn_cm)

    print("\n========== 手写 Mini-batch Logistic Regression ==========")
    print(f"手写模型训练集准确率：{acc_train_hand:.4f}")
    print(f"手写模型测试集准确率：{acc_test_hand:.4f}")
    print("\n手写模型测试集分类报告：")
    print(handmade_report)
    print("手写模型测试集混淆矩阵：")
    print(handmade_cm)

    with open(RESULT_TXT_PATH, "w", encoding="utf-8") as f:
        f.write("sklearn LogisticRegression\n")
        f.write(f"训练集准确率: {acc_train_sklearn:.4f}\n")
        f.write(f"测试集准确率: {acc_test_sklearn:.4f}\n\n")
        f.write("测试集分类报告:\n")
        f.write(sklearn_report)
        f.write("\n测试集混淆矩阵:\n")
        f.write(str(sklearn_cm))

        f.write("\n\n手写 Mini-batch Logistic Regression\n")
        f.write(f"训练集准确率: {acc_train_hand:.4f}\n")
        f.write(f"测试集准确率: {acc_test_hand:.4f}\n\n")
        f.write("测试集分类报告:\n")
        f.write(handmade_report)
        f.write("\n测试集混淆矩阵:\n")
        f.write(str(handmade_cm))

    print("结果文本已保存到：", RESULT_TXT_PATH)


# ====================== 主程序 ======================
def main():
    print("项目根目录：", ROOT)
    print("Titanic 数据目录：", DATA_DIR)

    # 使用统一数据清洗函数
    X_train_raw, y_train_series, X_test_raw, y_test_series, clean_info = (
        load_and_clean_titanic_train_test(DATA_DIR)
    )

    print("\n========== Titanic 数据清洗结果 ==========")
    print("训练集 X 形状：", X_train_raw.shape)
    print("训练集 y 形状：", y_train_series.shape)
    print("测试集 X 形状：", X_test_raw.shape)

    if y_test_series is not None:
        print("测试集 y 形状：", y_test_series.shape)
    else:
        raise ValueError("测试集没有标签列，无法计算逻辑回归准确率。")

    print("训练集标签列：", clean_info["train_label_col"])
    print("测试集标签列：", clean_info["test_label_col"])
    print("删除的常数列：", clean_info["constant_cols"])
    print("基础清洗后的特征列：", clean_info["feature_columns"])

    # 编码和归一化
    X_train, X_test, scaler, feature_info = prepare_logistic_features(
        X_train_raw,
        X_test_raw,
    )

    y_train = y_train_series.values.astype(int)
    y_test = y_test_series.values.astype(int)

    print("\n========== 逻辑回归特征处理结果 ==========")
    print("数值列：", feature_info["numeric_cols"])
    print("类别列：", feature_info["categorical_cols"])
    print("编码后特征数量：", len(feature_info["encoded_columns"]))
    print("训练集矩阵形状：", X_train.shape)
    print("测试集矩阵形状：", X_test.shape)

    # ====================== sklearn 逻辑回归 ======================
    sklearn_model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        C=1.0,
        random_state=42,
    )

    sklearn_model.fit(X_train, y_train)

    y_pred_train_sklearn = sklearn_model.predict(X_train)
    y_pred_test_sklearn = sklearn_model.predict(X_test)

    acc_train_sklearn = accuracy_score(y_train, y_pred_train_sklearn)
    acc_test_sklearn = accuracy_score(y_test, y_pred_test_sklearn)

    # ====================== 手写逻辑回归 ======================
    w, b, losses = mini_batch_logistic_regression(
        X_train,
        y_train,
        lr=0.08,
        epochs=400,
        batch_size=32,
        lam=0.05,
        random_state=42,
    )

    y_pred_train_hand, prob_train_hand = predict_handmade_logistic(X_train, w, b)
    y_pred_test_hand, prob_test_hand = predict_handmade_logistic(X_test, w, b)

    acc_train_hand = accuracy_score(y_train, y_pred_train_hand)
    acc_test_hand = accuracy_score(y_test, y_pred_test_hand)

    # ====================== 输出结果 ======================
    print_and_save_report(
        y_test,
        y_pred_test_sklearn,
        y_pred_test_hand,
        acc_train_sklearn,
        acc_test_sklearn,
        acc_train_hand,
        acc_test_hand,
    )

    # ====================== 保存 loss 图 ======================
    plot_loss(losses, LOSS_FIG_PATH)

    # ====================== 保存预测结果 ======================
    result_df = pd.DataFrame(
        {
            "true_label": y_test,
            "sklearn_pred": y_pred_test_sklearn,
            "handmade_pred": y_pred_test_hand,
            "handmade_probability": prob_test_hand,
        }
    )

    result_df.to_csv(PRED_PATH, index=False, encoding="utf-8-sig")

    print("预测结果已保存到：", PRED_PATH)
    print("\n程序运行结束。")


if __name__ == "__main__":
    main()