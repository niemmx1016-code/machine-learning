from pathlib import Path
import sys
import joblib

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 cifar10_test.py")


# ====================== 路径设置 ======================
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_loader import load_image_folder_dataset, load_cifar_cache


DATA_DIR = ROOT / "data" / "cifar10_images"
TEST_DIR = DATA_DIR / "test"
CACHE_DIR = DATA_DIR / "cache"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "ann_cifar10_model.pkl"
HISTORY_PATH = MODEL_DIR / "ann_cifar10_history.pkl"
CACHE_PATH = CACHE_DIR / "cifar10_ann_cache.npz"

PRED_PATH = RESULT_DIR / "ann_cifar10_predictions.csv"


print("项目根目录：", ROOT)
print("CIFAR10 测试数据目录：", TEST_DIR)


# ====================== 检查模型 ======================
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"没有找到模型文件：{MODEL_PATH}\n"
        f"请先运行 src/ann/cifar10_train.py 训练模型。"
    )


# ====================== 加载模型 ======================
model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
class_names = model_package["class_names"]
image_size = model_package["image_size"]

print("模型加载成功：", MODEL_PATH)
print("类别名称：", class_names)


# ====================== 读取测试数据 ======================
cache_data = load_cifar_cache(CACHE_PATH)

if cache_data is not None:
    print("检测到缓存文件，直接读取测试集缓存：", CACHE_PATH)
    X_train_cache, y_train_cache, X_test, y_test, class_names_cache = cache_data

    if class_names_cache != class_names:
        raise ValueError(
            "缓存中的类别名称和模型中的类别名称不一致，请删除 cache 后重新训练。"
        )
else:
    print("没有检测到缓存，开始从测试图片文件夹读取数据...")

    X_test, y_test, class_names_test = load_image_folder_dataset(
        TEST_DIR,
        image_size=image_size,
        max_images_per_class=None,
    )

    if class_names_test != class_names:
        raise ValueError(
            "测试集类别名称和模型类别名称不一致！\n"
            f"测试集类别：{class_names_test}\n"
            f"模型类别：{class_names}"
        )


print("\n========== CIFAR10 测试数据 ==========")
print("测试集 X 形状：", X_test.shape)
print("测试集 y 形状：", y_test.shape)


# ====================== 模型预测 ======================
y_pred = model.predict(X_test)

test_acc = accuracy_score(y_test, y_pred)

print("\n========== ANN CIFAR10 测试结果 ==========")
print(f"测试集准确率：{test_acc:.4f}")

print("\n分类报告：")
print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

print("混淆矩阵：")
print(confusion_matrix(y_test, y_pred))


# ====================== 保存预测结果 ======================
result_df = pd.DataFrame(
    {
        "true_label_id": y_test,
        "predicted_label_id": y_pred,
        "true_label_name": [class_names[i] for i in y_test],
        "predicted_label_name": [class_names[i] for i in y_pred],
    }
)

result_df.to_csv(PRED_PATH, index=False, encoding="utf-8-sig")
print("\n预测结果已保存到：", PRED_PATH)


# ====================== 重新显示训练阶段 Loss 和 Accuracy 曲线 ======================
if HISTORY_PATH.exists():
    history = joblib.load(HISTORY_PATH)

    loss_curve = history.get("loss_curve", [])
    validation_scores = history.get("validation_scores", [])

    if len(loss_curve) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(loss_curve, linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("ANN CIFAR10 Training Loss Curve Loaded in Test")
        plt.grid(True)

        loss_path = RESULT_DIR / "ann_cifar10_test_show_loss_curve.png"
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
        plt.title("ANN CIFAR10 Validation Accuracy Curve Loaded in Test")
        plt.grid(True)

        acc_path = RESULT_DIR / "ann_cifar10_test_show_accuracy_curve.png"
        plt.savefig(acc_path, dpi=300, bbox_inches="tight")
        print("准确率曲线已保存到：", acc_path)

        plt.show()
    else:
        print("训练历史中没有 validation_scores，无法绘制准确率曲线。")
else:
    print("没有找到训练历史文件，因此无法重新绘制 loss 和 accuracy 曲线。")


print("\n程序运行结束。")