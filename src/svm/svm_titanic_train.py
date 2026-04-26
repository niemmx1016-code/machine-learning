from pathlib import Path
import sys
import pickle

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


print("程序开始运行 svm_titanic_train.py")


# ====================== 路径设置 ======================
# 当前文件：src/svm/svm_titanic_train.py
# parents[0] = svm
# parents[1] = src
# parents[2] = 项目根目录
ROOT = Path(__file__).resolve().parents[2]

# 保证直接点 VS Code 右上角小三角运行时，也能导入 src.utils
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_cleaning import (
    load_and_clean_titanic_train_test,
    get_titanic_feature_types,
)


DATA_DIR = ROOT / "data" / "titanic"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "svm_titanic_model.pkl"

MODEL_DIR.mkdir(exist_ok=True)


# ====================== OneHotEncoder 兼容不同 sklearn 版本 ======================
def make_onehot_encoder():
    """
    新版 sklearn 使用 sparse_output=False，
    旧版 sklearn 使用 sparse=False。
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# ====================== 构建 SVM 模型 ======================
def build_model(X):
    numeric_features, categorical_features = get_titanic_feature_types(X)

    print("数值特征：", numeric_features)
    print("类别特征：", categorical_features)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_onehot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", SVC(C=1.0, kernel="rbf", gamma="scale")),
        ]
    )

    return model, numeric_features, categorical_features


# ====================== 主程序 ======================
def main():
    print("项目根目录：", ROOT)
    print("Titanic 数据目录：", DATA_DIR)

    # 使用统一清洗函数读取并清洗 train/test
    X_train, y_train, X_test, y_test, clean_info = load_and_clean_titanic_train_test(DATA_DIR)

    print("\n========== Titanic 数据清洗结果 ==========")
    print("训练集 X 形状：", X_train.shape)
    print("训练集 y 形状：", y_train.shape)
    print("测试集 X 形状：", X_test.shape)

    if y_test is not None:
        print("测试集 y 形状：", y_test.shape)
    else:
        print("测试集没有标签列。")

    print("训练集标签列：", clean_info["train_label_col"])
    print("测试集标签列：", clean_info["test_label_col"])
    print("删除的常数列：", clean_info["constant_cols"])
    print("最终特征列：", clean_info["feature_columns"])

    print("\n开始构建 SVM 模型...")
    model, numeric_features, categorical_features = build_model(X_train)

    print("开始训练 SVM 模型...")
    model.fit(X_train, y_train)

    save_data = {
        "model": model,
        "clean_info": clean_info,
        "feature_columns": clean_info["feature_columns"],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(save_data, f)

    print("\n训练完成！")
    print("模型已保存到：", MODEL_PATH)


if __name__ == "__main__":
    main()