from pathlib import Path
import sys
import time
import numpy as np
from collections import Counter


# ====================== 路径设置 ======================
# 当前文件：src/knn/knn_titanic.py
# parents[0] = knn
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import (
    prepare_titanic_knn_features,
    prepare_titanic_kdtree_features,
)


DATA_DIR = ROOT / "data" / "titanic"

# KD-tree 最近邻结果打印数量
# 如果想打印全部测试样本，可以改成 None
SHOW_KD_DETAIL_NUM = 10


# ====================== 基础工具函数 ======================
def vote(labels):
    """
    多数投票函数。
    KNN 的分类结果由最近 k 个邻居的标签共同决定。
    """
    return Counter(labels).most_common(1)[0][0]


def accuracy(y_pred, y_true):
    """
    计算准确率。
    """
    return np.mean(y_pred == y_true)


# ====================== 手写 KNN ======================
def knn_predict_one(x, X_train, y_train, k):
    """
    对单个测试样本进行 KNN 预测。
    """
    # 计算当前测试样本与所有训练样本之间的欧式距离
    distances = np.sqrt(np.sum((X_train - x) ** 2, axis=1))

    # 找到距离最近的 k 个训练样本下标
    nearest_indices = np.argsort(distances)[:k]

    # 取出这 k 个邻居的标签
    nearest_labels = y_train[nearest_indices]

    # 多数投票得到预测结果
    return vote(nearest_labels)


def knn_predict(X_test, X_train, y_train, k):
    """
    对整个测试集进行 KNN 预测。
    """
    preds = []

    for x in X_test:
        pred = knn_predict_one(x, X_train, y_train, k)
        preds.append(pred)

    return np.array(preds)


def run_manual_knn(X_train, y_train, X_test, y_test):
    """
    遍历 k=3 到 k=10，寻找测试集准确率最高的 k。
    """
    print("\n========== 手写 KNN 结果 ==========")

    best_k = None
    best_acc = -1
    best_pred = None

    for k in range(3, 11):
        start_time = time.time()

        y_pred = knn_predict(X_test, X_train, y_train, k)

        acc = accuracy(y_pred, y_test)

        end_time = time.time()

        print(f"k = {k}, 测试准确率 = {acc:.4f}, 用时 = {end_time - start_time:.4f} 秒")

        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_pred = y_pred

    print(f"\n最好的 k = {best_k}, 最好准确率 = {best_acc:.4f}")

    return best_k, best_acc, best_pred


# ====================== KD-tree 节点与构造函数 ======================
class KDNode:
    """
    KD-tree 节点类。

    point：当前节点的数据点坐标
    index：该点在训练集中的下标
    axis：当前节点按照哪个维度划分
    left：左子树
    right：右子树
    """

    def __init__(self, point, index, axis, left=None, right=None):
        self.point = point
        self.index = index
        self.axis = axis
        self.left = left
        self.right = right


def build_kdtree(points, indices, depth=0):
    """
    递归构造 KD-tree。
    """
    if len(points) == 0:
        return None

    # 特征维度数量。这里是 Age 和 Fare 两维。
    k = points.shape[1]

    # 当前层按照哪个维度划分
    axis = depth % k

    # 按照当前维度排序
    sorted_order = np.argsort(points[:, axis])
    points = points[sorted_order]
    indices = indices[sorted_order]

    # 取中位数作为当前节点
    mid = len(points) // 2

    node = KDNode(
        point=points[mid],
        index=indices[mid],
        axis=axis,
        left=build_kdtree(points[:mid], indices[:mid], depth + 1),
        right=build_kdtree(points[mid + 1:], indices[mid + 1:], depth + 1),
    )

    return node


def print_kdtree(node, depth=0, max_depth=3):
    """
    打印 KD-tree 前几层，避免输出过多。
    """
    if node is None or depth > max_depth:
        return

    indent = "  " * depth

    axis_name = "Age" if node.axis == 0 else "Fare"

    print(
        f"{indent}depth={depth}, 按 {axis_name} 划分, "
        f"训练集下标={node.index}, point={node.point}"
    )

    print_kdtree(node.left, depth + 1, max_depth)
    print_kdtree(node.right, depth + 1, max_depth)


# ====================== KD-tree 最近邻分类 ======================
def query_kdtree_neighbors(X_train_kd, X_test_kd, k=5):
    """
    查询 KD-tree 中每个测试样本最近的 k 个邻居。
    优先使用 sklearn 的 KDTree，如果不可用，则改用 numpy 暴力计算。
    """
    try:
        from sklearn.neighbors import KDTree

        tree = KDTree(X_train_kd)
        distances, neighbor_indices = tree.query(X_test_kd, k=k)

        return neighbor_indices

    except Exception:
        print("没有 sklearn.neighbors.KDTree，改用 numpy 暴力计算最近邻。")

        all_distances = np.sqrt(
            np.sum((X_test_kd[:, None, :] - X_train_kd[None, :, :]) ** 2, axis=2)
        )

        neighbor_indices = np.argsort(all_distances, axis=1)[:, :k]

        return neighbor_indices


def run_kdtree_knn(X_train_kd, y_train, X_test_kd, y_test, k=5):
    """
    使用 Age 和 Fare 两个特征，进行 KD-tree 最近邻分类。
    """
    print("\n========== 手写构造 KD-tree 前几层 ==========")

    indices = np.arange(len(X_train_kd))
    kd_root = build_kdtree(X_train_kd, indices)

    print_kdtree(kd_root, max_depth=3)

    print(f"\n========== KD-tree 最近 {k} 个点分类结果 ==========")

    neighbor_indices = query_kdtree_neighbors(
        X_train_kd,
        X_test_kd,
        k=k,
    )

    kd_preds = []

    for i in range(len(X_test_kd)):
        nearest_idx = neighbor_indices[i]

        nearest_labels = y_train[nearest_idx]

        pred = vote(nearest_labels)

        kd_preds.append(pred)

        if SHOW_KD_DETAIL_NUM is None or i < SHOW_KD_DETAIL_NUM:
            print(
                f"第 {i} 个测试样本：最近{k}个标签 = {nearest_labels}, "
                f"预测 = {pred}, 真实 = {y_test[i]}"
            )

    if SHOW_KD_DETAIL_NUM is not None and len(X_test_kd) > SHOW_KD_DETAIL_NUM:
        print(f"... 后面还有 {len(X_test_kd) - SHOW_KD_DETAIL_NUM} 个测试样本，已省略详细输出。")

    kd_preds = np.array(kd_preds)

    kd_acc = accuracy(kd_preds, y_test)

    print(f"\nKD-tree 测试准确率 = {kd_acc:.4f}")

    return kd_acc, kd_preds


# ====================== 主程序 ======================
def main():
    print("程序开始运行 knn_titanic.py")
    print("项目根目录：", ROOT)
    print("Titanic 数据目录：", DATA_DIR)

    # =================================================
    # 1. 使用 data_cleaning.py 准备普通 KNN 特征
    # =================================================
    X_train, y_train, X_test, y_test, info = prepare_titanic_knn_features(DATA_DIR)

    print("\n========== Titanic KNN 数据清洗结果 ==========")
    print("训练特征形状：", X_train.shape)
    print("测试特征形状：", X_test.shape)
    print("训练标签形状：", y_train.shape)

    if y_test is None:
        raise ValueError("测试集没有标签列，无法计算 KNN 测试准确率。")

    print("测试标签形状：", y_test.shape)

    print("训练集标签列：", info["train_label_col"])
    print("测试集标签列：", info["test_label_col"])
    print("删除的常数列：", info["constant_cols"])
    print("KNN 数值列：", info["knn_num_cols"])
    print("KNN 类别列：", info["knn_cat_cols"])
    print("KNN 编码后特征数量：", len(info["knn_encoded_columns"]))

    # =================================================
    # 2. 手写 KNN 分类
    # =================================================
    best_k, best_acc, best_pred = run_manual_knn(
        X_train,
        y_train,
        X_test,
        y_test,
    )

    # =================================================
    # 3. 使用 data_cleaning.py 准备 KD-tree 特征
    # =================================================
    X_train_kd, y_train_kd, X_test_kd, y_test_kd, kd_info = prepare_titanic_kdtree_features(DATA_DIR)

    print("\n========== Titanic KD-tree 数据清洗结果 ==========")
    print("KD-tree 使用特征：", kd_info["kd_features"])
    print("KD-tree 训练特征形状：", X_train_kd.shape)
    print("KD-tree 测试特征形状：", X_test_kd.shape)

    if y_test_kd is None:
        raise ValueError("测试集没有标签列，无法计算 KD-tree 测试准确率。")

    # =================================================
    # 4. KD-tree 最近邻分类
    # =================================================
    kd_acc, kd_pred = run_kdtree_knn(
        X_train_kd,
        y_train_kd,
        X_test_kd,
        y_test_kd,
        k=5,
    )

    # =================================================
    # 5. 汇总结果
    # =================================================
    print("\n========== KNN 作业汇总 ==========")
    print(f"手写 KNN 最佳 k = {best_k}, 最佳准确率 = {best_acc:.4f}")
    print(f"KD-tree 测试准确率 = {kd_acc:.4f}")

    if best_acc >= kd_acc:
        print("结论：使用全部清洗后特征的手写 KNN 效果更好。")
    else:
        print("结论：仅使用 Age 和 Fare 的 KD-tree 最近邻效果更好。")


if __name__ == "__main__":
    main()