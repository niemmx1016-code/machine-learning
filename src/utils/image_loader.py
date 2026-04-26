from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp"]

CIFAR10_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# =====================================================
# 通用图片读取函数
# =====================================================
def get_class_dirs(data_dir, class_names=None):
    """
    获取图片分类数据集中的类别文件夹。

    如果传入 class_names，则按指定类别顺序读取；
    如果不传，则自动读取 data_dir 下的文件夹并排序。
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"图片数据文件夹不存在：{data_dir}")

    if class_names is not None:
        class_dirs = []
        valid_class_names = []

        for class_name in class_names:
            class_dir = data_dir / class_name
            if class_dir.exists() and class_dir.is_dir():
                class_dirs.append(class_dir)
                valid_class_names.append(class_name)

        if len(class_dirs) == 0:
            raise ValueError(f"{data_dir} 下没有找到指定类别文件夹：{class_names}")

        return class_dirs, valid_class_names

    class_dirs = [
        p for p in data_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    ]

    if len(class_dirs) == 0:
        raise ValueError(
            f"{data_dir} 下没有找到类别文件夹。"
            f"请确认结构是否为 train/类别名/图片文件"
        )

    class_dirs = sorted(class_dirs, key=lambda x: x.name)
    class_names = [p.name for p in class_dirs]

    return class_dirs, class_names


def load_image_paths(data_dir, class_names=None, max_images_per_class=None):
    """
    读取图片路径和标签。

    返回：
    image_paths, labels, class_names

    image_paths: 图片路径列表
    labels: 标签数组
    class_names: 类别名列表
    """
    data_dir = Path(data_dir)

    class_dirs, class_names = get_class_dirs(data_dir, class_names)

    image_paths = []
    labels = []

    print("识别到的类别：", class_names)

    for label, class_dir in enumerate(class_dirs):
        paths = []

        for ext in IMAGE_EXTENSIONS:
            paths.extend(class_dir.rglob(f"*{ext}"))

        paths = sorted(paths)

        if max_images_per_class is not None:
            paths = paths[:max_images_per_class]

        print(f"类别 {class_dir.name}，图片数量：{len(paths)}")

        for path in paths:
            image_paths.append(path)
            labels.append(label)

    return image_paths, np.array(labels, dtype=np.int64), class_names


def read_rgb_image(path, image_size=(32, 32)):
    """
    读取 RGB 图片，并归一化到 0~1。
    """
    img = Image.open(path).convert("RGB")
    img = img.resize(image_size)

    arr = np.array(img, dtype=np.float32) / 255.0

    return arr


def read_gray_image(path, image_size=(32, 32)):
    """
    读取灰度图片，并归一化到 0~1。

    HOG 和原始灰度像素 KNN 都使用这个函数。
    """
    img = Image.open(path).convert("L")
    img = img.resize(image_size)

    arr = np.array(img, dtype=np.float32) / 255.0

    return arr


# =====================================================
# 给 ANN CIFAR10 用的函数
# =====================================================
def load_image_folder_dataset(data_dir, image_size=(32, 32), max_images_per_class=None):
    """
    读取图片分类数据集，并把 RGB 图片展平成一维向量。

    返回：
    X, y, class_names

    X: 形状为 (样本数, 32*32*3)
    y: 标签编号
    class_names: 类别名称列表
    """

    image_paths, y, class_names = load_image_paths(
        data_dir,
        class_names=None,
        max_images_per_class=max_images_per_class,
    )

    X_list = []

    for path in image_paths:
        try:
            arr = read_rgb_image(path, image_size=image_size)
            arr = arr.reshape(-1)
            X_list.append(arr)
        except Exception as e:
            print(f"跳过无法读取的图片：{path}，原因：{e}")

    if len(X_list) == 0:
        raise ValueError(f"没有成功读取到任何图片：{data_dir}")

    X = np.array(X_list, dtype=np.float32)

    return X, y, class_names


def save_cifar_cache(cache_path, X_train, y_train, X_test, y_test, class_names):
    """
    保存 CIFAR10 读取后的缓存，避免每次重新读取图片。
    """

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(exist_ok=True, parents=True)

    np.savez_compressed(
        cache_path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=np.array(class_names),
    )


def load_cifar_cache(cache_path):
    """
    读取 CIFAR10 缓存。
    """

    cache_path = Path(cache_path)

    if not cache_path.exists():
        return None

    data = np.load(cache_path, allow_pickle=True)

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    class_names = data["class_names"].tolist()

    return X_train, y_train, X_test, y_test, class_names


# =====================================================
# 给 HOG + KNN CIFAR10 用的函数
# =====================================================
def extract_hog_features(image_paths, cache_path=None, image_size=(32, 32)):
    """
    提取 HOG 特征。

    HOG 主要关注图片的边缘、轮廓和梯度方向，
    比直接使用原始像素更适合传统机器学习分类器。
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(exist_ok=True, parents=True)

        if cache_path.exists():
            print("读取 HOG 缓存特征：", cache_path)
            return np.load(cache_path)

    try:
        from skimage.feature import hog
    except ImportError:
        raise ImportError(
            "当前环境没有安装 scikit-image，无法提取 HOG 特征。\n"
            "请在 Anaconda Prompt 中运行：conda install scikit-image -y"
        )

    features = []

    print("开始提取 HOG 特征...")

    for path in image_paths:
        gray = read_gray_image(path, image_size=image_size)

        feature = hog(
            gray,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=False,
            feature_vector=True,
        )

        features.append(feature)

    features = np.array(features, dtype=np.float32)

    if cache_path is not None:
        np.save(cache_path, features)
        print("保存 HOG 缓存特征：", cache_path)

    return features


def extract_raw_gray_features(image_paths, cache_path=None, image_size=(32, 32)):
    """
    提取原始灰度像素特征。

    与 HOG 不同，这里不提取边缘特征，而是直接把灰度图展平成向量。
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(exist_ok=True, parents=True)

        if cache_path.exists():
            print("读取原始像素缓存特征：", cache_path)
            return np.load(cache_path)

    features = []

    print("开始提取原始灰度像素特征...")

    for path in image_paths:
        gray = read_gray_image(path, image_size=image_size)
        feature = gray.reshape(-1)
        features.append(feature)

    features = np.array(features, dtype=np.float32)

    if cache_path is not None:
        np.save(cache_path, features)
        print("保存原始像素缓存特征：", cache_path)

    return features


def load_cifar10_paths_for_knn(
    train_dir,
    test_dir,
    class_names=None,
    max_images_per_class=None,
):
    """
    为 CIFAR10 KNN 读取 train/test 图片路径和标签。

    返回：
    train_paths, y_train, test_paths, y_test, class_names
    """
    if class_names is None:
        class_names = CIFAR10_CLASS_NAMES

    train_paths, y_train, train_class_names = load_image_paths(
        train_dir,
        class_names=class_names,
        max_images_per_class=max_images_per_class,
    )

    test_paths, y_test, test_class_names = load_image_paths(
        test_dir,
        class_names=class_names,
        max_images_per_class=max_images_per_class,
    )

    if train_class_names != test_class_names:
        raise ValueError(
            "训练集和测试集类别名称不一致！\n"
            f"训练集类别：{train_class_names}\n"
            f"测试集类别：{test_class_names}"
        )

    return train_paths, y_train, test_paths, y_test, train_class_names


def prepare_cifar10_knn_features(
    train_dir,
    test_dir,
    cache_dir,
    image_size=(32, 32),
    max_images_per_class=None,
):
    """
    为 HOG + KNN 准备 CIFAR10 特征。

    返回：
    X_train_hog, X_test_hog, X_train_raw, X_test_raw, y_train, y_test, class_names
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True, parents=True)

    train_paths, y_train, test_paths, y_test, class_names = load_cifar10_paths_for_knn(
        train_dir=train_dir,
        test_dir=test_dir,
        class_names=CIFAR10_CLASS_NAMES,
        max_images_per_class=max_images_per_class,
    )

    print("训练集图片数量：", len(train_paths))
    print("测试集图片数量：", len(test_paths))
    print("训练集标签形状：", y_train.shape)
    print("测试集标签形状：", y_test.shape)

    X_train_hog = extract_hog_features(
        train_paths,
        cache_path=cache_dir / "X_train_hog_knn.npy",
        image_size=image_size,
    )

    X_test_hog = extract_hog_features(
        test_paths,
        cache_path=cache_dir / "X_test_hog_knn.npy",
        image_size=image_size,
    )

    X_train_raw = extract_raw_gray_features(
        train_paths,
        cache_path=cache_dir / "X_train_raw_gray_knn.npy",
        image_size=image_size,
    )

    X_test_raw = extract_raw_gray_features(
        test_paths,
        cache_path=cache_dir / "X_test_raw_gray_knn.npy",
        image_size=image_size,
    )

    return X_train_hog, X_test_hog, X_train_raw, X_test_raw, y_train, y_test, class_names