from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


print("程序开始运行 gd.py")


# ====================== 路径设置 ======================
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import load_house_regression_data


DATA_DIR = ROOT / "data" / "house_data"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)


# ====================== 基础工具函数 ======================
def add_bias(X):
    """
    增加偏置项。
    """
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def standardize_by_train(X_train, X_test):
    """
    用训练集的均值和标准差标准化 X。
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std


def standardize_y_by_train(y_train, y_test):
    """
    用训练集的均值和标准差标准化 y。
    梯度下降在 y 标准化后通常更稳定。
    """
    mean = y_train.mean()
    std = y_train.std()

    if std == 0:
        std = 1

    y_train_scaled = (y_train - mean) / std
    y_test_scaled = (y_test - mean) / std

    return y_train_scaled, y_test_scaled, mean, std


def restore_y(y_scaled, y_mean, y_std):
    """
    把标准化后的预测值还原成真实房价。
    """
    return y_scaled * y_std + y_mean


def compute_loss(X, y, beta):
    """
    均方误差。
    这里的 y 是标准化后的 y，所以 loss 也是标准化尺度下的 loss。
    """
    pred = X @ beta
    return np.mean((pred - y) ** 2)


# ======================
# 1. 批量梯度下降 BGD
# ======================
def batch_gradient_descent(X, y, lr=0.005, epochs=1000):
    beta = np.zeros(X.shape[1])
    loss_history = []

    n = X.shape[0]

    for epoch in range(epochs):
        grad = (2 / n) * X.T @ (X @ beta - y)

        beta = beta - lr * grad

        loss = compute_loss(X, y, beta)
        loss_history.append(loss)

        if not np.isfinite(loss):
            raise ValueError("BGD 出现 loss 非有限值，请降低学习率。")

    return beta, loss_history


# ======================
# 2. 随机梯度下降 SGD
# ======================
def stochastic_gradient_descent(X, y, lr=0.001, epochs=300, random_state=42):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        indices = rng.permutation(n)

        for i in indices:
            xi = X[i]
            yi = y[i]

            grad = 2 * xi * (xi @ beta - yi)

            beta = beta - lr * grad

        loss = compute_loss(X, y, beta)
        loss_history.append(loss)

        if not np.isfinite(loss):
            raise ValueError("SGD 出现 loss 非有限值，请降低学习率。")

    return beta, loss_history


# ======================
# 3. 小批量梯度下降 Mini-batch GD
# ======================
def mini_batch_gradient_descent(X,y,lr=0.005,epochs=600,batch_size=16,random_state=42,):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    rng = np.random.default_rng(random_state)

    for epoch in range(epochs):
        indices = rng.permutation(n)

        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, n, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]

            grad = (2 / len(X_batch)) * X_batch.T @ (X_batch @ beta - y_batch)

            beta = beta - lr * grad

        loss = compute_loss(X, y, beta)
        loss_history.append(loss)

        if not np.isfinite(loss):
            raise ValueError("Mini-batch GD 出现 loss 非有限值，请降低学习率。")

    return beta, loss_history


# ====================== 评价和绘图函数 ======================
def evaluate_regression(y_true, y_pred, name):
    """
    在真实房价尺度上计算评价指标。
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n========== {name} 评价结果 ==========")
    print(f"MSE：{mse:.4f}")
    print(f"RMSE：{rmse:.4f}")
    print(f"MAE：{mae:.4f}")
    print(f"R2：{r2:.4f}")

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def plot_loss(loss_dict, save_path):
    """
    绘制三种梯度下降方法的 loss 曲线。
    同时保存普通坐标和对数坐标两张图。
    """

    # 普通坐标
    plt.figure(figsize=(8, 5))

    for name, losses in loss_dict.items():
        plt.plot(losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Gradient Descent Loss Curve")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print("普通 Loss 曲线已保存到：", save_path)

    plt.show()

    # 对数坐标，更容易观察后期收敛过程
    log_save_path = save_path.with_name(save_path.stem + "_log.png")

    plt.figure(figsize=(8, 5))

    for name, losses in loss_dict.items():
        plt.semilogy(losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Loss (log scale)")
    plt.title("Gradient Descent Loss Curve - Log Scale")
    plt.legend()
    plt.grid(True)

    plt.savefig(log_save_path, dpi=300, bbox_inches="tight")
    print("对数 Loss 曲线已保存到：", log_save_path)

    plt.show()

def plot_prediction(y_true, y_pred, title, save_path):
    """
    绘制真实房价和预测房价的散点图。
    """
    plt.figure(figsize=(7, 6))

    plt.scatter(y_true, y_pred, alpha=0.7)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())

    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title(title)
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print("预测效果图已保存到：", save_path)

    plt.show()


# ====================== 主程序 ======================
def main():
    print("项目根目录：", ROOT)
    print("房价数据目录：", DATA_DIR)

    X_df, y_series, info = load_house_regression_data(DATA_DIR)

    print("\n========== 房价数据读取结果 ==========")
    print("数据路径：", info["data_path"])
    print("数据形状：", info["data_shape"])
    print("目标列：", info["target_col"])
    print("特征列：", info["feature_cols"])

    X = X_df.values.astype(float)
    y = y_series.values.astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    X_train_scaled, X_test_scaled, X_mean, X_std = standardize_by_train(
        X_train,
        X_test,
    )

    y_train_scaled, y_test_scaled, y_mean, y_std = standardize_y_by_train(
        y_train,
        y_test,
    )

    X_train_bias = add_bias(X_train_scaled)
    X_test_bias = add_bias(X_test_scaled)

    loss_dict = {}

    print("\n=== 批量梯度下降 BGD ===")
    beta_bgd, loss_bgd = batch_gradient_descent(
        X_train_bias,
        y_train_scaled,
        lr=0.005,
        epochs=500,
    )
    loss_dict["BGD"] = loss_bgd

    print("\n=== 随机梯度下降 SGD ===")
    beta_sgd, loss_sgd = stochastic_gradient_descent(
        X_train_bias,
        y_train_scaled,
        lr=0.001,
        epochs=300,
        random_state=42,
    )
    loss_dict["SGD"] = loss_sgd

    print("\n=== 小批量梯度下降 Mini-batch ===")
    beta_mgd, loss_mgd = mini_batch_gradient_descent(
        X_train_bias,
        y_train_scaled,
        lr=0.005,
        epochs=500,
        batch_size=16,
        random_state=42,
    )
    loss_dict["Mini-batch"] = loss_mgd

    # ====================== Loss 曲线 ======================
    loss_path = RESULT_DIR / "gd_house_loss_curve.png"
    plot_loss(loss_dict, loss_path)

    # ====================== 预测并还原真实房价 ======================
    y_pred_bgd_scaled = X_test_bias @ beta_bgd
    y_pred_sgd_scaled = X_test_bias @ beta_sgd
    y_pred_mgd_scaled = X_test_bias @ beta_mgd

    y_pred_bgd = restore_y(y_pred_bgd_scaled, y_mean, y_std)
    y_pred_sgd = restore_y(y_pred_sgd_scaled, y_mean, y_std)
    y_pred_mgd = restore_y(y_pred_mgd_scaled, y_mean, y_std)

    bgd_metrics = evaluate_regression(y_test, y_pred_bgd, "BGD 测试集")
    sgd_metrics = evaluate_regression(y_test, y_pred_sgd, "SGD 测试集")
    mgd_metrics = evaluate_regression(y_test, y_pred_mgd, "Mini-batch 测试集")

    # ====================== 预测效果图 ======================
    plot_prediction(
        y_test,
        y_pred_bgd,
        f"BGD Prediction (R2={bgd_metrics['R2']:.4f})",
        RESULT_DIR / "gd_bgd_prediction.png",
    )

    plot_prediction(
        y_test,
        y_pred_sgd,
        f"SGD Prediction (R2={sgd_metrics['R2']:.4f})",
        RESULT_DIR / "gd_sgd_prediction.png",
    )

    plot_prediction(
        y_test,
        y_pred_mgd,
        f"Mini-batch Prediction (R2={mgd_metrics['R2']:.4f})",
        RESULT_DIR / "gd_minibatch_prediction.png",
    )

    print("\n========== 梯度下降方法对比 ==========")

    metrics_list = [
        ("BGD", bgd_metrics),
        ("SGD", sgd_metrics),
        ("Mini-batch", mgd_metrics),
    ]

    best_method = max(metrics_list, key=lambda item: item[1]["R2"])

    for name, metrics in metrics_list:
        print(
            f"{name}: "
            f"R2={metrics['R2']:.4f}, "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}"
        )

    print(f"\n当前效果最好的方法：{best_method[0]}")

    print("\n程序运行结束。")


if __name__ == "__main__":
    main()