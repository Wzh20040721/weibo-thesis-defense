"""从实验结果生成所有特征重要性图

这个脚本会：
1. 从实验结果中提取特征重要性数据
2. 生成4张特征重要性图（带说明）
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
from xgboost import DMatrix
from weibo_thesis.explain import aggregate_xgboost_shap_summary


def generate_all_feature_plots(experiment_path: str | Path) -> dict[str, Path]:
    """从实验结果生成所有特征重要性图

    Args:
        experiment_path: 实验结果目录路径

    Returns:
        dict: 生成的图文件路径
    """
    experiment_path = Path(experiment_path)

    print(f"处理实验: {experiment_path}")

    # 1. 加载模型和数据
    model_path = experiment_path / "models" / "model.joblib"
    if not model_path.exists():
        print(f"  ⚠️ 模型文件不存在: {model_path}")
        return {}

    print("  加载模型和数据...")
    model = joblib.load(model_path)

    data_dir = experiment_path / "data"
    X_test = np.load(data_dir / "X_test.npz")
    # 转换为稀疏矩阵格式
    from scipy import sparse
    X_test_sparse = sparse.csr_matrix((X_test['data'], X_test['indices'], X_test['indptr']), shape=X_test['shape'])

    y_test = np.load(data_dir / "y_test.npy")

    with open(data_dir / "feature_names.json", 'r', encoding='utf-8') as f:
        feature_names = json.load(f)

    # 2. 计算SHAP值
    print("  计算SHAP值...")
    try:
        # 获取XGBoost booster
        booster = model.get_booster() if hasattr(model, 'get_booster') else model
        dmatrix = DMatrix(X_test_sparse)
        shap_values = booster.predict(dmatrix, pred_contribs=True)

        # 创建SHAP summary
        shap_matrix = shap_values[:, :-1]  # 去掉BIAS项
        summary_rows = []
        for i, name in enumerate(feature_names):
            feature_shap = shap_matrix[:, i]
            summary_rows.append({
                "feature": name,
                "mean_abs_shap": float(np.mean(np.abs(feature_shap))),
                "std_abs_shap": float(np.std(np.abs(feature_shap))),
                "max_abs_shap": float(np.max(np.abs(feature_shap))),
                "mean_shap": float(np.mean(feature_shap)),
            })
        summary_df = pd.DataFrame(summary_rows)

        # 保存SHAP summary
        summary_csv = data_dir / "shap_summary.csv"
        summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
        print(f"  ✓ SHAP summary已保存: {summary_csv}")

    except Exception as e:
        print(f"  ⚠️ SHAP计算失败: {e}")
        return {}

    # 3. 生成4张图
    print("  生成特征重要性图...")
    try:
        from src.scripts.generate_feature_importance_with_text import (
            generate_4_feature_importance_plots,
        )

        plots_dir = experiment_path / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        paths = generate_4_feature_importance_plots(
            summary_df,
            plots_dir,
            model_name="Model C",
        )

        print("\n  生成的图:")
        for name, path in paths.items():
            if path:
                print(f"    ✓ {name}: {path.name}")

        return paths

    except Exception as e:
        print(f"  ⚠️ 图生成失败: {e}")
        import traceback
        traceback.print_exc()
        return {}


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="从实验结果生成所有特征重要性图")
    parser.add_argument("experiment_path", help="实验结果目录路径")
    parser.add_argument("--show", action="store_true", help="显示生成的图")

    args = parser.parse_args()

    paths = generate_all_feature_plots(args.experiment_path)

    if paths:
        print("\n✅ 所有图生成完成！")
        if args.show:
            import matplotlib.pyplot as plt
            plt.show()
    else:
        print("\n❌ 图生成失败")


if __name__ == "__main__":
    import json
    main()
