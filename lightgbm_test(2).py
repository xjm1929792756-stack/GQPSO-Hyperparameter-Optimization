import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from pyswarm import pso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from G_QPSO import GQPSO

"""
这段代码没有做标准化，不做标准化的话，那就三个代码都不做。
三个算法的代码数据预处理的部分应该是一样的
"""

# 读取数据
data = pd.read_excel(r"D:\WeiXin\WeChat Files\wxid_qtmfkso7mluj22\FileStorage\File\2025-07\数据集.xlsx",
                     sheet_name='Sheet1')
X_col = data.iloc[:, :-1]
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# # 处理缺失值
# print(f"处理前 - 缺失值数量: X: {X.isna().sum().sum()}, y: {y.isna().sum()}")
#
# # 对于特征，使用中位数填充（更稳健）
# X = X.fillna(X.median())
#
# # 对于目标变量，使用中位数填充
# y = y.fillna(y.median())
#
# print(f"处理后 - 缺失值数量: X: {X.isna().sum().sum()}, y: {y.isna().sum()}")

# 定义参数搜索范围
param_bounds = [
    (0.01, 0.3),  # learning_rate
    (20, 100),  # num_leaves
    (5, 15),  # max_depth
    (10, 100),  # min_child_samples
    (0.6, 1.0)  # subsample
]

# 设置K折交叉验证
n_splits = 5
# kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

'''
pso和模型训练部分需要5折交叉验证，PSO过程可以放到kfold_log_evaluation中
'''

# 训练最终模型 - 使用完整训练集
# final_model = lgb.LGBMRegressor(
#     learning_rate=best_params[0],
#     num_leaves=int(best_params[1]),
#     max_depth=int(best_params[2]),
#     min_child_samples=int(best_params[3]),
#     subsample=best_params[4],
#     n_estimators=500,
#     random_state=42
#
#
# )

# 训练模型并提取历史记录

"""
这里不需要训练整个数据集
"""


# history = final_model.fit(X, y)

# 修复属性名称错误
# final_params = {
#     'learning_rate': final_model.learning_rate,
#     'num_leaves': final_model.num_leaves,
#     'max_depth': final_model.max_depth,
#     'min_child_samples': final_model.min_child_samples,
#     'subsample': final_model.subsample
# }


# 定义对数评估函数 - 使用K折交叉验证评估最终模型
def kfold_log_evaluation(n_splits=5):
    best_final_model = None
    best_final_params = None
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    all_log_metrics = []
    all_preds = []
    all_trues = []
    kfold_mse = []  # 用于记录每折的MSE
    best_r2 = -1

    for fold, (train_index, test_index) in enumerate(kf.split(X)):

        # 优化目标函数 - 使用K折交叉验证
        def objective(params):
            kfold_errors = []
            """
            这里不需要划分5次数据集， 只需要基于当前的训练集进行最优参数查找
            """
            # for train_index, val_index in kf.split(X):
            # X_train_k, X_val_k = X[train_index], X[test_index]
            # y_train_k, y_val_k = y[train_index], y[test_index]

            model = lgb.LGBMRegressor(
                learning_rate=params[0],
                num_leaves=int(params[1]),
                max_depth=int(params[2]),
                min_child_samples=int(params[3]),
                subsample=params[4],
                n_estimators=100,
                random_state=42,
                verbosity=-1  # 减少输出
            )

            cv_scores = []

            # for train_index, val_index in kf.split(X):
            # 划分训练集和验证集
            X_train_cv, X_val_cv = X[train_index], X[test_index]
            y_train_cv, y_val_cv = y[train_index], y[test_index]

            # 对每一折单独进行标准化
            scaler_X_cv = StandardScaler()
            scaler_y_cv = StandardScaler()

            X_train_cv_scaled = scaler_X_cv.fit_transform(X_train_cv)
            X_val_cv_scaled = scaler_X_cv.transform(X_val_cv)

            y_train_cv_scaled = scaler_y_cv.fit_transform(y_train_cv.reshape(-1, 1)).flatten()

            # 训练模型
            model.fit(X_train_cv_scaled, y_train_cv_scaled)

            # 预测并评估
            y_val_pred_scaled = model.predict(X_val_cv_scaled)
            y_val_pred = scaler_y_cv.inverse_transform(y_val_pred_scaled.reshape(-1, 1)).flatten()

            # 计算R²
            cv_scores.append(r2_score(y_val_cv, y_val_pred))

            return -np.mean(cv_scores)  # 最小化负的R²

        # 运行PSO优化
        print("开始PSO优化过程...")
        try:
            # 使用pyswarm库的PSO
            # best_params, best_mse = pso(
            #     objective,
            #     swarmsize=20,
            #     maxiter=50,  # 减少迭代次数以节省时间，K折已经更稳健
            #     lb=[b[0] for b in param_bounds],
            #     ub=[b[1] for b in param_bounds],
            #     debug=True
            # )
            best_params, best_score, history = GQPSO(objective, 5, 20, lb=[b[0] for b in param_bounds],
                                                     ub=[b[1] for b in param_bounds], maxit=50, maxeval=30000)

            print("PSO优化完成！")
            print(f"找到的最佳参数: {best_params}")
            print(f"最低平均MSE: {best_score:.6f}")
        except Exception as e:
            print(f"PSO优化过程中出错: {e}")
            # 使用默认参数作为备选方案
            best_params = [0.1, 50, 8, 20, 0.8]
            print(f"使用备选参数: {best_params}")
            best_mse = objective(best_params)  # 评估备选参数

        X_train, X_val = X[train_index], X[test_index]
        y_train, y_val = y[train_index], y[test_index]

        # 使用参数重新训练模型
        fold_model = lgb.LGBMRegressor(
            learning_rate=best_params[0],
            num_leaves=int(best_params[1]),
            max_depth=int(best_params[2]),
            min_child_samples=int(best_params[3]),
            subsample=best_params[4],
            n_estimators=500,
            random_state=42
        )

        # 标准化处理
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_val)

        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

        # 训练模型
        fold_history = fold_model.fit(X_train_scaled, y_train_scaled)

        # 在验证集上预测
        # y_pred = fold_model.predict(X_val)

        # 预测与反标准化
        y_pred_scaled = fold_model.predict(X_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

        # 保存预测结果用于汇总
        all_preds.extend(y_pred)
        all_trues.extend(y_val)

        # 计算当前折的MSE（用于后续绘制折线图）
        fold_mse = mean_squared_error(y_val, y_pred)
        kfold_mse.append(fold_mse)

        # 处理零和负值 - 添加小常数
        epsilon = 1e-12
        y_val_pos = np.where(y_val <= 0, epsilon, y_val)
        y_pred_pos = np.where(y_pred <= 0, epsilon, y_pred)

        # 对数变换
        log_val = np.log(y_val_pos)
        log_pred = np.log(y_pred_pos)

        # 计算指标
        fold_metrics = {
            'fold': fold + 1,
            'MSE_log': mean_squared_error(log_val, log_pred),
            'RMSE_log': np.sqrt(mean_squared_error(log_val, log_pred)),
            'MAE_log': mean_absolute_error(log_val, log_pred),
            'R²_log': r2_score(log_val, log_pred),
            'MSE': fold_mse,  # 保存原始MSE
            'R²': r2_score(y_val, y_pred)
        }
        all_log_metrics.append(fold_metrics)

        if best_r2 < fold_metrics['R²_log']:
            best_r2 = fold_metrics['R²_log']
            best_final_model = fold_model
            best_final_params = best_params

        print(f"折 {fold + 1} 评估结果:")
        print(f"  对数MSE: {fold_metrics['MSE_log']:.4f} | 对数R²: {fold_metrics['R²_log']:.4f}")
        print(f"  原始MSE: {fold_metrics['MSE']:.4f} | 原始R²: {fold_metrics['R²']:.4f}")
        print("-" * 50)

    # 绘制K折MSE折线图
    if all_log_metrics:
        plt.figure(figsize=(12, 6))
        folds = list(range(1, n_splits + 1))
        mse_values = [m['MSE'] for m in all_log_metrics]

        plt.plot(folds, mse_values, 'bo-', linewidth=2, markersize=8)
        plt.title('K折交叉验证 MSE 变化', fontsize=16)
        plt.xlabel('折数', fontsize=14)
        plt.ylabel('MSE', fontsize=14)
        plt.xticks(folds)
        plt.grid(True, linestyle='--', alpha=0.7)

        # 标记最小和最大MSE点
        min_mse_idx = np.argmin(mse_values)
        max_mse_idx = np.argmax(mse_values)
        min_mse = mse_values[min_mse_idx]
        max_mse = mse_values[max_mse_idx]

        plt.scatter(min_mse_idx + 1, min_mse, color='green', s=150, zorder=5, label=f'最小MSE: {min_mse:.4f}')
        plt.scatter(max_mse_idx + 1, max_mse, color='red', s=150, zorder=5, label=f'最大MSE: {max_mse:.4f}')

        # 添加平均值线
        avg_mse = np.mean(mse_values)
        plt.axhline(y=avg_mse, color='purple', linestyle='--', label=f'平均MSE: {avg_mse:.4f}')

        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig('kfold_mse_chart.png', dpi=300)
        plt.show()

    # 计算所有折的平均指标
    avg_metrics = {}
    for metric in ['MSE_log', 'RMSE_log', 'MAE_log', 'R²_log', 'MSE', 'R²']:
        avg_metrics[metric] = np.mean([m[metric] for m in all_log_metrics])

    # 汇总所有预测的对数尺度评估
    all_trues_pos = np.where(np.array(all_trues) <= 0, epsilon, np.array(all_trues))
    all_preds_pos = np.where(np.array(all_preds) <= 0, epsilon, np.array(all_preds))
    log_all_true = np.log(all_trues_pos)
    log_all_pred = np.log(all_preds_pos)

    avg_metrics['MSE_log_full'] = mean_squared_error(log_all_true, log_all_pred)
    avg_metrics['RMSE_log_full'] = np.sqrt(avg_metrics['MSE_log_full'])
    avg_metrics['MAE_log_full'] = mean_absolute_error(log_all_true, log_all_pred)
    avg_metrics['R²_log_full'] = r2_score(log_all_true, log_all_pred)

    return all_log_metrics, avg_metrics, best_final_model, best_final_params


# 使用K折交叉验证评估最终模型性能
print("\n" + "=" * 40)
print("使用K折交叉验证评估最终模型性能")
print("=" * 40)

fold_metrics, avg_metrics, best_final_model, best_final_params = kfold_log_evaluation(n_splits)

# 打印平均评估结果
print("\nK折交叉验证平均结果:")
print(f"平均对数MSE: {avg_metrics['MSE_log']:.4f}")
print(f"平均对数RMSE: {avg_metrics['RMSE_log']:.4f}")
print(f"平均对数MAE: {avg_metrics['MAE_log']:.4f}")
print(f"平均对数R²: {avg_metrics['R²_log']:.4f}")
print(f"平均原始MSE: {avg_metrics['MSE']:.4e}")
print(f"平均原始R²: {avg_metrics['R²']:.4f}")

print("\n所有预测结果的对数尺度汇总评估:")
print(f"汇总对数MSE: {avg_metrics['MSE_log_full']:.4f}")
print(f"汇总对数RMSE: {avg_metrics['RMSE_log_full']:.4f}")
print(f"汇总对数MAE: {avg_metrics['MAE_log_full']:.4f}")
print(f"汇总对数R²: {avg_metrics['R²_log_full']:.4f}")

# 输出最佳参数
print("\nPSO找到的最佳参数组合：")
print(f"learning_rate: {best_final_params[0]:.4f}")
print(f"num_leaves: {int(best_final_params[1])}")
print(f"max_depth: {int(best_final_params[2])}")
print(f"min_child_samples: {int(best_final_params[3])}")
print(f"subsample: {best_final_params[4]:.4f}")

"""
特征重要性分析可以从5次模型训练中选择效果最好的模型进行特征重要性分析
"""
# 特征重要性分析
print("\n特征重要性：")
importance = pd.DataFrame({
    '特征': X_col.columns,
    '重要性': best_final_model.feature_importances_
}).sort_values('重要性', ascending=False)
print(importance.head(10))  # 只显示前10个重要特征

# 保存特征重要性图
plt.figure(figsize=(12, 8))

"""
绘图部分，图片中的中文改成英文
"""

if not importance.empty:
    top_features = importance.head(10)
    plt.barh(top_features['特征'], top_features['重要性'], color='skyblue')
    plt.title('Top 10 重要特征', fontsize=16)
    plt.xlabel('重要性分数', fontsize=14)
    plt.ylabel('特征', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300)
    plt.show()

# 绘制预测值与真实值的散点图（原始值和对数值）
plt.figure(figsize=(15, 6))

# 原始值散点图
plt.subplot(1, 2, 1)
if len(y) > 0:

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_final = scaler_X.fit_transform(X)
    y_final = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    y_pred_all = best_final_model.predict(X_final)
    plt.scatter(y_final, y_pred_all, alpha=0.6)
    min_val = min(y_final.min(), y_pred_all.min())
    max_val = max(y_final.max(), y_pred_all.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.title('预测值 vs 真实值（原始尺度）', fontsize=14)
    plt.xlabel('真实值', fontsize=12)
    plt.ylabel('预测值', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.3)

# 对数值散点图（添加小常数避免负数）
plt.subplot(1, 2, 2)
if len(y) > 0:
    epsilon = 1e-12
    # y_pos = np.maximum(y, epsilon)  # 确保没有负数
    # preds_pos = np.maximum(y_pred_all, epsilon)

    y_pos=y+epsilon
    preds_pos=y_pred_all+epsilon

    log_y = np.log(y_pos)
    log_preds = np.log(preds_pos)

    plt.scatter(log_y, log_preds, alpha=0.6)
    # min_log = min(log_y.min(), log_preds.min())
    # max_log = max(log_y.max(), log_preds.max())
    # print(min_log)
    # log_preds=[x for x in log_preds if x is not np.nan]
    # log_preds=np.array(log_preds)
    print( [np.nanmin(log_preds), np.nanmax(log_preds)],[log_y.min(), log_y.max()])




    plt.plot([log_y.min(), log_y.max()], [np.nanmin(log_preds), np.nanmax(log_preds)], 'r--')
    plt.title('预测值 vs 真实值（对数尺度）', fontsize=14)
    plt.xlabel('真实值（对数）', fontsize=12)
    plt.ylabel('预测值（对数）', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('predictions_scatter.png', dpi=300)
plt.show()

# 保存模型预测结果到CSV
if len(y) > 0:
    results_df = pd.DataFrame({
        '真实值': y,
        '预测值': y_pred_all,
        '对数真实值': np.log(np.maximum(y, epsilon)),
        '对数预测值': np.log(np.maximum(y_pred_all, epsilon))
    })
    results_df.to_csv('预测结果.csv', index=False, encoding='utf-8-sig')
    print("预测结果已保存到'预测结果.csv'")
