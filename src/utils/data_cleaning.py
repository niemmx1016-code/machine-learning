from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# 通用读取函数
# =====================================================
def read_csv_file(file_path):
    """
    读取 csv 文件。
    如果 utf-8 读取失败，就尝试 gbk，避免中文路径或中文内容报错。
    """
    file_path = Path(file_path)

    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="gbk")


# =====================================================
# Titanic 基础清洗函数
# =====================================================
def normalize_column_name(name):
    """
    标准化列名，用于忽略大小写和首尾空格。
    """
    return str(name).strip().lower()


def find_label_column(df):
    """
    自动寻找 Titanic 标签列。
    兼容 Survived、survived、2urvived 等情况。
    """
    possible_label_cols = [
        "Survived",
        "survived",
        "2urvived",
        "label",
        "target",
    ]

    col_map = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for name in possible_label_cols:
        key = normalize_column_name(name)
        if key in col_map:
            return col_map[key]

    return None


def find_column_ignore_case(df, possible_names):
    """
    忽略大小写查找列名。
    例如 Age / age / AGE 都可以识别。
    """
    col_map = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for name in possible_names:
        key = normalize_column_name(name)
        if key in col_map:
            return col_map[key]

    raise ValueError(
        f"找不到这些列名：{possible_names}，当前列名为：{list(df.columns)}"
    )


def find_columns_ignore_case(df, possible_names):
    """
    忽略大小写查找多个可能存在的列。
    找到就返回真实列名，找不到则跳过。
    """
    result = []

    col_map = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for name in possible_names:
        key = normalize_column_name(name)
        if key in col_map:
            result.append(col_map[key])

    return result


def clean_single_titanic_dataframe(df, label_required=False):
    """
    清洗单个 Titanic DataFrame。

    主要工作：
    1. 去掉列名前后空格
    2. 自动识别标签列
    3. 删除 PassengerId、Name、Ticket、Cabin 等不适合直接训练的列
    4. 分离 X 和 y

    返回：
    X, y, info
    """

    df = df.copy()

    # 去掉列名前后空格，防止 "Survived " 这种隐藏问题
    df.columns = [str(col).strip() for col in df.columns]

    # 删除全空行
    df = df.dropna(how="all")

    # 自动寻找标签列
    label_col = find_label_column(df)

    if label_required and label_col is None:
        raise ValueError(
            f"没有找到 Titanic 标签列，当前列名为：{list(df.columns)}"
        )

    # 提取标签
    if label_col is not None:
        df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
        df = df.dropna(subset=[label_col])
        y = df[label_col].astype(int)
    else:
        y = None

    # 删除不适合作为特征的列
    useless_cols = find_columns_ignore_case(
        df,
        [
            "PassengerId",
            "Passengerid",
            "Name",
            "Ticket",
            "Cabin",
        ],
    )

    drop_cols = []

    if label_col is not None:
        drop_cols.append(label_col)

    drop_cols.extend(useless_cols)

    # 去重，避免重复列名
    drop_cols = list(dict.fromkeys(drop_cols))

    X = df.drop(columns=drop_cols, errors="ignore")

    info = {
        "label_col": label_col,
        "drop_cols": drop_cols,
        "columns_after_basic_cleaning": list(X.columns),
    }

    return X, y, info


def clean_titanic_train_test(train_df, test_df):
    """
    同时清洗 Titanic 训练集和测试集。

    这样做的好处：
    1. train 和 test 使用同一套清洗规则
    2. 自动删除训练集中无意义的常数列，例如 zero、zero.1、zero.2
    3. 自动保证测试集特征列顺序和训练集一致

    返回：
    X_train, y_train, X_test, y_test, info
    """

    # 先分别做基础清洗
    X_train, y_train, train_info = clean_single_titanic_dataframe(
        train_df,
        label_required=True,
    )

    X_test, y_test, test_info = clean_single_titanic_dataframe(
        test_df,
        label_required=False,
    )

    # 删除训练集中没有信息量的常数列
    # 比如 zero、zero.1、zero.2 这类列
    constant_cols = [
        col for col in X_train.columns
        if X_train[col].nunique(dropna=False) <= 1
    ]

    if constant_cols:
        X_train = X_train.drop(columns=constant_cols, errors="ignore")

    # 测试集也删除同样的常数列
    X_test = X_test.drop(
        columns=[col for col in constant_cols if col in X_test.columns],
        errors="ignore",
    )

    # 以训练集特征列为标准
    feature_columns = list(X_train.columns)

    # 如果测试集缺少某些训练集特征，则补空值
    for col in feature_columns:
        if col not in X_test.columns:
            X_test[col] = np.nan

    # 如果测试集多出训练集没有的列，则删除
    X_test = X_test[feature_columns]

    info = {
        "train_label_col": train_info["label_col"],
        "test_label_col": test_info["label_col"],
        "train_drop_cols": train_info["drop_cols"],
        "test_drop_cols": test_info["drop_cols"],
        "constant_cols": constant_cols,
        "feature_columns": feature_columns,
    }

    return X_train, y_train, X_test, y_test, info


def find_existing_file(data_dir, candidate_names):
    """
    在 data_dir 中按候选文件名查找文件。
    """
    data_dir = Path(data_dir)

    for name in candidate_names:
        path = data_dir / name
        if path.exists():
            return path

    raise FileNotFoundError(
        f"在 {data_dir} 中没有找到以下任何文件：{candidate_names}"
    )


def load_and_clean_titanic_train_test(data_dir):
    """
    直接从 data/titanic 文件夹中读取并清洗 Titanic 训练集和测试集。

    默认适配你的文件名：
    titanic_train_knn.csv
    titanic_test_knn.csv
    """

    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Titanic 数据文件夹不存在：{data_dir}")

    train_path = find_existing_file(
        data_dir,
        [
            "titanic_train_knn.csv",
            "train.csv",
            "titanic_train.csv",
        ],
    )

    test_path = find_existing_file(
        data_dir,
        [
            "titanic_test_knn.csv",
            "test.csv",
            "titanic_test.csv",
        ],
    )

    train_df = read_csv_file(train_path)
    test_df = read_csv_file(test_path)

    X_train, y_train, X_test, y_test, info = clean_titanic_train_test(
        train_df,
        test_df,
    )

    info["train_path"] = train_path
    info["test_path"] = test_path

    return X_train, y_train, X_test, y_test, info


# =====================================================
# 给 sklearn / ANN / SVM / Logistic 这类模型用的表格预处理辅助函数
# 注意：这些模型通常可以用 Pipeline 继续做缺失值填充、标准化和 OneHot
# 所以这里不强行转成 numpy。
# =====================================================
def get_titanic_feature_types(X):
    """
    根据 DataFrame 自动区分数值特征和类别特征。
    """
    numeric_features = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    return numeric_features, categorical_features


# =====================================================
# 给手写 KNN 用的完整预处理函数
# =====================================================
def prepare_titanic_knn_features(data_dir):
    """
    为手写 KNN 准备 Titanic 特征。

    功能：
    1. 调用 load_and_clean_titanic_train_test 统一读取 train/test
    2. 自动清洗 Titanic 数据
    3. 数值列缺失值用训练集均值填充
    4. 类别列缺失值用 Unknown 填充
    5. one-hot 编码
    6. 使用训练集 min-max 参数归一化训练集和测试集
    7. 返回 numpy 数组，方便手写 KNN 使用

    返回：
    X_train, y_train, X_test, y_test, info
    """

    X_train_raw, y_train, X_test_raw, y_test, info = load_and_clean_titanic_train_test(data_dir)

    X_train_raw = X_train_raw.copy()
    X_test_raw = X_test_raw.copy()

    # 区分类别列和数值列
    cat_cols = X_train_raw.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    num_cols = [
        col for col in X_train_raw.columns
        if col not in cat_cols
    ]

    # 数值列：转为数值，缺失值用训练集均值填充
    for col in num_cols:
        X_train_raw[col] = pd.to_numeric(X_train_raw[col], errors="coerce")
        X_test_raw[col] = pd.to_numeric(X_test_raw[col], errors="coerce")

        mean_value = X_train_raw[col].mean()

        if pd.isna(mean_value):
            mean_value = 0

        X_train_raw[col] = X_train_raw[col].fillna(mean_value)
        X_test_raw[col] = X_test_raw[col].fillna(mean_value)

    # 类别列：缺失值填 Unknown
    for col in cat_cols:
        X_train_raw[col] = X_train_raw[col].fillna("Unknown")
        X_test_raw[col] = X_test_raw[col].fillna("Unknown")

    # one-hot 编码
    X_train_df = pd.get_dummies(X_train_raw)
    X_test_df = pd.get_dummies(X_test_raw)

    # 测试集严格对齐训练集编码后的列
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0)

    # min-max 归一化
    min_values = X_train_df.min()
    max_values = X_train_df.max()

    ranges = max_values - min_values
    ranges[ranges == 0] = 1

    X_train_df = (X_train_df - min_values) / ranges
    X_test_df = (X_test_df - min_values) / ranges

    X_train = X_train_df.values.astype(float)
    X_test = X_test_df.values.astype(float)

    y_train = y_train.values.astype(int)

    if y_test is not None:
        y_test = y_test.values.astype(int)

    info["knn_num_cols"] = num_cols
    info["knn_cat_cols"] = cat_cols
    info["knn_encoded_columns"] = list(X_train_df.columns)
    info["knn_min_values"] = min_values
    info["knn_ranges"] = ranges

    return X_train, y_train, X_test, y_test, info


# =====================================================
# 给 KD-tree 用的 Age + Fare 特征处理函数
# =====================================================
def prepare_titanic_kdtree_features(data_dir):
    """
    为 KD-tree 准备 Age 和 Fare 两个特征。

    这里单独准备，是因为你的 KD-tree 作业部分只使用 Age 和 Fare 两列。
    """

    X_train_raw, y_train, X_test_raw, y_test, info = load_and_clean_titanic_train_test(data_dir)

    X_train_raw = X_train_raw.copy()
    X_test_raw = X_test_raw.copy()

    age_col = find_column_ignore_case(X_train_raw, ["Age", "age"])
    fare_col = find_column_ignore_case(X_train_raw, ["Fare", "fare"])

    X_train_kd_df = X_train_raw[[age_col, fare_col]].copy()
    X_test_kd_df = X_test_raw[[age_col, fare_col]].copy()

    # 缺失值处理
    for col in [age_col, fare_col]:
        X_train_kd_df[col] = pd.to_numeric(X_train_kd_df[col], errors="coerce")
        X_test_kd_df[col] = pd.to_numeric(X_test_kd_df[col], errors="coerce")

        mean_value = X_train_kd_df[col].mean()

        if pd.isna(mean_value):
            mean_value = 0

        X_train_kd_df[col] = X_train_kd_df[col].fillna(mean_value)
        X_test_kd_df[col] = X_test_kd_df[col].fillna(mean_value)

    # min-max 归一化
    kd_min = X_train_kd_df.min()
    kd_max = X_train_kd_df.max()

    kd_range = kd_max - kd_min
    kd_range[kd_range == 0] = 1

    X_train_kd_df = (X_train_kd_df - kd_min) / kd_range
    X_test_kd_df = (X_test_kd_df - kd_min) / kd_range

    X_train_kd = X_train_kd_df.values.astype(float)
    X_test_kd = X_test_kd_df.values.astype(float)

    y_train = y_train.values.astype(int)

    if y_test is not None:
        y_test = y_test.values.astype(int)

    info["kd_features"] = [age_col, fare_col]
    info["kd_min"] = kd_min
    info["kd_range"] = kd_range

    return X_train_kd, y_train, X_test_kd, y_test, info
# =====================================================
# House Price 回归数据读取函数
# =====================================================
def load_house_regression_data(data_dir):
    """
    读取房价回归数据。

    默认适配：
    data/house_data/house_data.csv

    支持的目标列：
    y / price / Price / SalePrice / 房价 / 价格 / 总价

    如果存在 x1, x2, x3, x4，则优先使用这四列作为特征。
    """

    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"房价数据文件夹不存在：{data_dir}")

    candidate_files = [
        data_dir / "house_data.csv",
        data_dir / "house_data.xlsx",
        data_dir / "house_data.xls",
    ]

    data_path = None

    for path in candidate_files:
        if path.exists():
            data_path = path
            break

    if data_path is None:
        for path in data_dir.iterdir():
            if path.suffix.lower() in [".csv", ".xlsx", ".xls"]:
                data_path = path
                break

    if data_path is None:
        raise FileNotFoundError(f"在 {data_dir} 中没有找到房价数据文件。")

    if data_path.suffix.lower() == ".csv":
        df = read_csv_file(data_path)
    else:
        df = pd.read_excel(data_path)

    df = df.dropna(how="all")
    df.columns = [str(col).strip() for col in df.columns]

    possible_target_cols = [
        "y",
        "price",
        "Price",
        "PRICE",
        "SalePrice",
        "saleprice",
        "房价",
        "价格",
        "总价",
        "target",
    ]

    target_col = None

    for col in possible_target_cols:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        target_col = df.columns[-1]

    # 优先使用 x1, x2, x3, x4
    preferred_features = ["x1", "x2", "x3", "x4"]

    if all(col in df.columns for col in preferred_features):
        feature_cols = preferred_features
    else:
        numeric_cols = df.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col != target_col]

    if len(feature_cols) == 0:
        raise ValueError("没有找到可用于房价预测的数值特征列。")

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    df = df.dropna(subset=[target_col])

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # 特征缺失值用均值填充
    for col in feature_cols:
        mean_value = X[col].mean()

        if pd.isna(mean_value):
            mean_value = 0

        X[col] = X[col].fillna(mean_value)

    info = {
        "data_path": data_path,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "data_shape": df.shape,
    }

    return X, y, info