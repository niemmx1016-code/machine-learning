from pathlib import Path
import sys
import joblib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 titanic_test.py")


# ====================== 路径设置 ======================
# 当前文件位置：src/ann/titanic_test.py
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

RESULT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "ann_titanic_model.pkl"
HISTORY_PATH = MODEL_DIR / "ann_titanic_history.pkl"
PRED_PATH = RESULT_DIR / "ann_titanic_predictions.csv"


print("项目根目录：", ROOT)
print("Titanic 数据目录：", DATA_DIR)


# ====================== 检查模型是否存在 ======================
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"没有找到模型文件：{MODEL_PATH}\n"
        f"请先运行 src/ann/titanic_train.py 训练模型。"
    )


# ====================== 加载模型 ======================
model_package = joblib.load(MODEL_PATH)
model = model_package["model"]

print("模型加载成功：", MODEL_PATH)


# ====================== 读取并清洗 Titanic train/test 数据 ======================
# 这里仍然调用同一个清洗函数，是为了保证测试集特征列和训练集完全一致
X_train_all, y_train_all, X_test, y_test, clean_info = load_and_clean_titanic_train_test(DATA_DIR)

print("\n========== Titanic 测试数据清洗结果 ==========")
print("测试集 X 形状：", X_test.shape)

if y_test is not None:
    print("测试集 y 形状：", y_test.shape)
else:
    print("测试集没有标签列，只能输出预测结果。")

print("训练集标签列：", clean_info["train_label_col"])
print("测试集标签列：", clean_info["test_label_col"])
print("删除的常数列：", clean_info["constant_cols"])
print("最终特征列：", clean_info["feature_columns"])


# ====================== 模型预测 ======================
y_pred = model.predict(X_test)


print("\n========== ANN Titanic 测试结果 ==========")

if y_test is not None:
    test_acc = accuracy_score(y_test, y_pred)

    print(f"测试集准确率：{test_acc:.4f}")

    print("\n分类报告：")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("混淆矩阵：")
    print(confusion_matrix(y_test, y_pred))
else:
    print("测试集中没有真实标签列，因此只输出预测结果。")


# ====================== 保存预测结果 ======================
# 为了保存完整结果，这里重新读取原始测试集
test_path = DATA_DIR / "titanic_test_knn.csv"

try:
    original_test_df = pd.read_csv(test_path)
except UnicodeDecodeError:
    original_test_df = pd.read_csv(test_path, encoding="gbk")

result_df = original_test_df.copy()
result_df["ANN_Predicted_Survived"] = y_pred

result_df.to_csv(PRED_PATH, index=False, encoding="utf-8-sig")

print("\n预测结果已保存到：", PRED_PATH)


# ====================== 重新显示训练阶段的 Loss 和 Accuracy 曲线 ======================
if HISTORY_PATH.exists():
    history = joblib.load(HISTORY_PATH)

    loss_curve = history.get("loss_curve", [])
    validation_scores = history.get("validation_scores", [])

    if len(loss_curve) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(loss_curve, linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("ANN Titanic Training Loss Curve")
        plt.grid(True)

        loss_path = RESULT_DIR / "ann_titanic_test_show_loss_curve.png"
        plt.savefig(loss_path, dpi=300, bbox_inches="tight")
        print("Loss 曲线已保存到：", loss_path)

        plt.show()
    else:
        print("训练历史中没有 loss_curve，无法绘制 Loss 曲线。")

    if len(validation_scores) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(validation_scores, linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Validation Accuracy")
        plt.title("ANN Titanic Validation Accuracy Curve")
        plt.grid(True)

        acc_path = RESULT_DIR / "ann_titanic_test_show_accuracy_curve.png"
        plt.savefig(acc_path, dpi=300, bbox_inches="tight")
        print("准确率曲线已保存到：", acc_path)

        plt.show()
    else:
        print("训练历史中没有 validation_scores，无法绘制准确率曲线。")

else:
    print("没有找到训练历史文件，因此无法重新绘制 loss 和 accuracy 曲线。")


print("\n程序运行结束。")