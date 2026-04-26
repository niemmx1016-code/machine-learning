from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


print("程序开始运行 ls.py")


# ====================== 路径设置 ======================
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import load_house_regression_data


DATA_DIR = ROOT / "data" / "house_data"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)


# ====================== 工具函数 ======================
def add_bias(X):
    """
    给特征矩阵增加偏置项。
    """
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def standardize_by_train(X_train, X_test):
    """
    使用训练集的均值和标准差，对训练集和测试集进行标准化。
    注意：测试集不能用自己的均值和标准差，否则会数据泄露。
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std


def least_squares(X, y):
    """
    最小二乘法求解。

    使用伪逆 pinv 比 inv(X.T @ X) 更稳定。
    """
    beta = np.linalg.pinv(X) @ y
    return beta


def evaluate_regression(y_true, y_pred, name):
    """
    计算回归评价指标。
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


def plot_prediction(y_true, y_pred, title, save_path):
    """
    绘制真实值 vs 预测值。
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

    X_train_bias = add_bias(X_train_scaled)
    X_test_bias = add_bias(X_test_scaled)

    print("\n开始训练最小二乘模型...")

    beta = least_squares(X_train_bias, y_train)

    print("训练完成！")
    print("模型参数 beta：", beta)

    y_train_pred = X_train_bias @ beta
    y_test_pred = X_test_bias @ beta

    evaluate_regression(y_train, y_train_pred, "最小二乘训练集")
    test_metrics = evaluate_regression(y_test, y_test_pred, "最小二乘测试集")

    save_path = RESULT_DIR / "ls_house_prediction.png"

    plot_prediction(
        y_test,
        y_test_pred,
        f"Least Squares House Price Prediction (R2={test_metrics['R2']:.4f})",
        save_path,
    )

    print("\n程序运行结束。")


if __name__ == "__main__":
    main()