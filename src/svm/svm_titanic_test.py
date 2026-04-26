from pathlib import Path
import sys
import pickle

import pandas as pd

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 svm_titanic_test.py")


# ====================== 路径设置 ======================
# 当前文件：src/svm/svm_titanic_test.py
# parents[0] = svm
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import (
    load_and_clean_titanic_train_test,
    read_csv_file,
)


DATA_DIR = ROOT / "data" / "titanic"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_PATH = MODEL_DIR / "svm_titanic_model.pkl"
RESULT_PATH = RESULT_DIR / "svm_test_predictions.csv"
TXT_RESULT_PATH = RESULT_DIR / "svm_test_result.txt"

RESULT_DIR.mkdir(exist_ok=True)


# ====================== 主程序 ======================
def main():
    print("项目根目录：", ROOT)
    print("Titanic 数据目录：", DATA_DIR)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{MODEL_PATH}\n"
            f"请先运行 src/svm/svm_titanic_train.py 训练模型。"
        )

    print("开始加载 SVM 模型...")
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]

    print("模型加载成功：", MODEL_PATH)

    # 使用统一清洗函数重新读取并清洗 train/test
    # 这样可以保证测试集特征列和训练时完全一致
    X_train, y_train, X_test, y_test, clean_info = load_and_clean_titanic_train_test(DATA_DIR)

    print("\n========== Titanic 测试数据清洗结果 ==========")
    print("测试集 X 形状：", X_test.shape)

    if y_test is not None:
        print("测试集 y 形状：", y_test.shape)
    else:
        print("测试集没有标签列，只输出预测结果。")

    print("训练集标签列：", clean_info["train_label_col"])
    print("测试集标签列：", clean_info["test_label_col"])
    print("删除的常数列：", clean_info["constant_cols"])
    print("最终特征列：", clean_info["feature_columns"])

    print("\n开始预测...")
    y_pred = model.predict(X_test)

    # ====================== 保存预测结果 ======================
    test_path = clean_info["test_path"]
    original_test_df = read_csv_file(test_path)

    result_df = original_test_df.copy()
    result_df["SVM_Predicted_Survived"] = y_pred

    if y_test is not None:
        result_df["true_label"] = y_test.values

    result_df.to_csv(RESULT_PATH, index=False, encoding="utf-8-sig")

    print("\n预测结果已保存到：", RESULT_PATH)

    # ====================== 输出测试结果 ======================
    if y_test is not None:
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        print("\n========== SVM Titanic 测试结果 ==========")
        print(f"测试准确率：{acc:.4f}")

        print("\n分类报告：")
        print(report)

        print("混淆矩阵：")
        print(cm)

        with open(TXT_RESULT_PATH, "w", encoding="utf-8") as f:
            f.write(f"测试准确率: {acc:.4f}\n\n")
            f.write("分类报告:\n")
            f.write(report)
            f.write("\n混淆矩阵:\n")
            f.write(str(cm))

        print("测试结果文本已保存到：", TXT_RESULT_PATH)

    else:
        print("\n测试集没有真实标签列，所以只完成预测，没有计算准确率。")


if __name__ == "__main__":
    main()