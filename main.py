from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

SCRIPTS = {
    "1": ("SVM 训练 Titanic", "src/svm/svm_titanic_train.py"),
    "2": ("SVM 测试 Titanic", "src/svm/svm_titanic_test.py"),
    "3": ("逻辑回归 Titanic", "src/logistic/logistics_regression_new.py"),
    "4": ("KNN Titanic", "src/knn/knn_titanic.py"),
    "5": ("最小二乘 房价预测", "src/regression/ls.py"),
    "6": ("梯度下降 房价预测", "src/regression/gd.py"),

    # ========== 20260429 ANN 作业 ==========
    "7": ("ANN 房价预测", "src/ann/ann_house_price.py"),
    "8": ("ANN Titanic 训练", "src/ann/titanic_train.py"),
    "9": ("ANN Titanic 测试", "src/ann/titanic_test.py"),
    "10": ("ANN CIFAR10 训练", "src/ann/cifar10_train.py"),
    "11": ("ANN CIFAR10 测试", "src/ann/cifar10_test.py"),
}


def show_menu():
    print("\n================ 机器学习作业统一入口 ================\n")
    for key, (name, _) in SCRIPTS.items():
        print(f"{key}. {name}")
    print("0. 退出")
    print("\n=====================================================")


def run_script(script_rel_path):
    script_path = ROOT / script_rel_path

    print(f"\n========== 开始运行: {script_rel_path} ==========")
    print("当前 main 使用的 Python：", sys.executable)
    print("当前工作目录：", ROOT)

    if not script_path.exists():
        print(f"脚本不存在：{script_path}")
        print(f"========== 运行失败: {script_rel_path} ==========")
        return

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(ROOT)
    )

    print(f"\n返回码: {result.returncode}")

    if result.returncode != 0:
        print(f"========== 运行失败: {script_rel_path} ==========")
    else:
        print(f"========== 运行完成: {script_rel_path} ==========")


def main():
    while True:
        show_menu()
        choice = input("请输入功能编号：").strip()

        if choice == "0":
            print("已退出程序。")
            break

        if choice not in SCRIPTS:
            print("输入无效，请重新输入。")
            continue

        _, script_rel_path = SCRIPTS[choice]
        run_script(script_rel_path)


if __name__ == "__main__":
    print("main 当前解释器：", sys.executable)
    main()