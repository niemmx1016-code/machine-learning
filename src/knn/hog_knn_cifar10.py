from pathlib import Path
import sys
import time

import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ====================== 路径设置 ======================
# 当前文件：src/knn/hog_knn_cifar10.py
# parents[0] = knn
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.image_loader import prepare_cifar10_knn_features


DATA_DIR = ROOT / "data" / "cifar10_images"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
CACHE_DIR = DATA_DIR / "cache"

RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

PRED_PATH = RESULT_DIR / "hog_knn_cifar10_predictions.csv"

# KNN 的 k 值
K = 5

# 图片尺寸
IMAGE_SIZE = (32, 32)

# 如果图片太多，KNN 会比较慢。
# 想使用全部图片就改成 None。
MAX_IMAGES_PER_CLASS = 1000


# ====================== KNN 分类函数 ======================
def run_knn(X_train, y_train, X_test, y_test, class_names, feature_name):
    """
    使用 sklearn KNN 分类器进行训练和测试。
    """
    print(f"\n========== {feature_name} + KNN 分类 ==========")

    start = time.time()

    knn = KNeighborsClassifier(
        n_neighbors=K,
        weights="distance",
        metric="euclidean",
        n_jobs=-1,
    )

    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    end = time.time()

    print(f"k = {K}")
    print(f"{feature_name} 测试准确率：{acc:.4f}")
    print(f"运行时间：{end - start:.2f} 秒")

    print("\n分类报告：")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            zero_division=0,
        )
    )

    print("混淆矩阵：")
    print(confusion_matrix(y_test, y_pred))

    return acc, y_pred


# ====================== 主程序 ======================
def main():
    print("程序开始运行 hog_knn_cifar10.py")
    print("项目根目录：", ROOT)
    print("CIFAR10 数据目录：", DATA_DIR)
    print("训练集目录：", TRAIN_DIR)
    print("测试集目录：", TEST_DIR)
    print("缓存目录：", CACHE_DIR)

    # =================================================
    # 1. 使用 image_loader.py 统一读取图片并提取特征
    # =================================================
    (
        X_train_hog,
        X_test_hog,
        X_train_raw,
        X_test_raw,
        y_train,
        y_test,
        class_names,
    ) = prepare_cifar10_knn_features(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        cache_dir=CACHE_DIR,
        image_size=IMAGE_SIZE,
        max_images_per_class=MAX_IMAGES_PER_CLASS,
    )

    print("\n========== CIFAR10 KNN 特征读取结果 ==========")
    print("类别名称：", class_names)
    print("HOG 训练特征形状：", X_train_hog.shape)
    print("HOG 测试特征形状：", X_test_hog.shape)
    print("原始像素训练特征形状：", X_train_raw.shape)
    print("原始像素测试特征形状：", X_test_raw.shape)

    # =================================================
    # 2. HOG 特征 + KNN
    # =================================================
    hog_acc, hog_pred = run_knn(
        X_train_hog,
        y_train,
        X_test_hog,
        y_test,
        class_names,
        "HOG特征",
    )

    # =================================================
    # 3. 原始灰度像素 + KNN
    # =================================================
    raw_acc, raw_pred = run_knn(
        X_train_raw,
        y_train,
        X_test_raw,
        y_test,
        class_names,
        "原始灰度像素",
    )

    # =================================================
    # 4. 保存预测结果
    # =================================================
    result_df = pd.DataFrame(
        {
            "true_label_id": y_test,
            "true_label_name": [class_names[i] for i in y_test],
            "hog_pred_id": hog_pred,
            "hog_pred_name": [class_names[i] for i in hog_pred],
            "raw_pred_id": raw_pred,
            "raw_pred_name": [class_names[i] for i in raw_pred],
        }
    )

    result_df.to_csv(PRED_PATH, index=False, encoding="utf-8-sig")

    print("\n预测结果已保存到：", PRED_PATH)

    # =================================================
    # 5. 对比结论
    # =================================================
    print("\n========== 对比结果 ==========")
    print(f"HOG + KNN 准确率：{hog_acc:.4f}")
    print(f"原始灰度像素 + KNN 准确率：{raw_acc:.4f}")

    if hog_acc > raw_acc:
        print("结论：HOG 特征效果更好，说明边缘和梯度方向信息比直接使用原始像素更适合 KNN 分类。")
    elif hog_acc < raw_acc:
        print("结论：原始灰度像素效果更好，可能是因为当前 HOG 参数还可以继续调整。")
    else:
        print("结论：两种特征效果相同。")


if __name__ == "__main__":
    main()