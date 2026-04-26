from pathlib import Path
import sys
import joblib

import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


print("程序开始运行 cifar10_train.py")


# ====================== 路径设置 ======================
ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_loader import (
    load_image_folder_dataset,
    save_cifar_cache,
    load_cifar_cache,
)


DATA_DIR = ROOT / "data" / "cifar10_images"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
CACHE_DIR = DATA_DIR / "cache"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "ann_cifar10_model.pkl"
HISTORY_PATH = MODEL_DIR / "ann_cifar10_history.pkl"
CACHE_PATH = CACHE_DIR / "cifar10_ann_cache.npz"


print("项目根目录：", ROOT)
print("CIFAR10 数据目录：", DATA_DIR)


# ====================== 参数设置 ======================
IMAGE_SIZE = (32, 32)

# 如果你的图片很多，第一次训练可能比较慢。
# 为了课程作业更容易跑通，可以先限制每类最多读取 1000 张。
# 如果你想用全部数据，把它改成 None。
MAX_IMAGES_PER_CLASS = 1000


# ====================== 读取数据 ======================
cache_data = load_cifar_cache(CACHE_PATH)

if cache_data is not None:
    print("检测到缓存文件，直接读取缓存：", CACHE_PATH)
    X_train, y_train, X_test, y_test, class_names = cache_data

else:
    print("没有检测到缓存，开始从图片文件夹读取数据...")

    X_train, y_train, class_names_train = load_image_folder_dataset(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        max_images_per_class=MAX_IMAGES_PER_CLASS,
    )

    X_test, y_test, class_names_test = load_image_folder_dataset(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        max_images_per_class=MAX_IMAGES_PER_CLASS,
    )

    if class_names_train != class_names_test:
        raise ValueError(
            "训练集和测试集的类别名称不一致！\n"
            f"训练集类别：{class_names_train}\n"
            f"测试集类别：{class_names_test}"
        )

    class_names = class_names_train

    save_cifar_cache(
        CACHE_PATH,
        X_train,
        y_train,
        X_test,
        y_test,
        class_names,
    )

    print("缓存已保存到：", CACHE_PATH)


print("\n========== CIFAR10 数据读取结果 ==========")
print("训练集 X 形状：", X_train.shape)
print("训练集 y 形状：", y_train.shape)
print("测试集 X 形状：", X_test.shape)
print("测试集 y 形状：", y_test.shape)
print("类别名称：", class_names)


# ====================== 打乱训练集 ======================
rng = np.random.default_rng(42)
indices = rng.permutation(len(X_train))

X_train = X_train[indices]
y_train = y_train[indices]


# ====================== ANN 分类模型 ======================
# CIFAR10 图片展开后是 32*32*3=3072 维
# 这里使用多层感知机进行分类
ann_model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,
    max_iter=100,
    batch_size=128,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=15,
    verbose=True,
)


# ====================== 训练模型 ======================
print("\n开始训练 ANN CIFAR10 分类模型...")

ann_model.fit(X_train, y_train)

print("训练完成！")


# ====================== 训练集验证分数 ======================
train_acc = ann_model.score(X_train, y_train)
test_pred = ann_model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)

print("\n========== ANN CIFAR10 训练结果 ==========")
print(f"训练集准确率：{train_acc:.4f}")
print(f"测试集准确率：{test_acc:.4f}")

print("\n测试集分类报告：")
print(classification_report(y_test, test_pred, target_names=class_names, zero_division=0))

print("测试集混淆矩阵：")
print(confusion_matrix(y_test, test_pred))


# ====================== 保存模型 ======================
model_package = {
    "model": ann_model,
    "class_names": class_names,
    "image_size": IMAGE_SIZE,
}

joblib.dump(model_package, MODEL_PATH)

print("\n模型已保存到：", MODEL_PATH)


# ====================== 保存训练历史 ======================
loss_curve = ann_model.loss_curve_

if hasattr(ann_model, "validation_scores_") and ann_model.validation_scores_ is not None:
    validation_scores = ann_model.validation_scores_
else:
    validation_scores = []

history = {
    "loss_curve": loss_curve,
    "validation_scores": validation_scores,
    "train_accuracy": train_acc,
    "test_accuracy": test_acc,
    "class_names": class_names,
}

joblib.dump(history, HISTORY_PATH)

print("训练历史已保存到：", HISTORY_PATH)


# ====================== 绘制 Loss 曲线 ======================
plt.figure(figsize=(8, 5))
plt.plot(loss_curve, linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ANN CIFAR10 Training Loss Curve")
plt.grid(True)

loss_path = RESULT_DIR / "ann_cifar10_loss_curve.png"
plt.savefig(loss_path, dpi=300, bbox_inches="tight")
print("Loss 曲线已保存到：", loss_path)

plt.show()


# ====================== 绘制 Accuracy 曲线 ======================
if len(validation_scores) > 0:
    plt.figure(figsize=(8, 5))
    plt.plot(validation_scores, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("ANN CIFAR10 Validation Accuracy Curve")
    plt.grid(True)

    acc_path = RESULT_DIR / "ann_cifar10_accuracy_curve.png"
    plt.savefig(acc_path, dpi=300, bbox_inches="tight")
    print("准确率曲线已保存到：", acc_path)

    plt.show()
else:
    print("没有 validation_scores_，因此未绘制准确率曲线。")


print("\n程序运行结束。")