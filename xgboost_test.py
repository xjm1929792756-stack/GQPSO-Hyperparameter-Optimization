import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from pyswarm import pso

from G_QPSO import GQPSO

# 1. 数据加载与预处理
data = pd.read_excel(r"D:\WeiXin\WeChat Files\wxid_qtmfkso7mluj22\FileStorage\File\2025-07\数据集.xlsx", sheet_name='Sheet1')
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values



# 3. 设置参数搜索范围
lb = [0.01, 50, 3, 0.5, 0.5]    # 下限：学习率, 树数量, 最大深度, 子样本, 列采样
ub = [0.3, 200, 10, 1.0, 1.0]   # 上限

# # 运行GQPSO优化
# print("开始优化超参数...")
# best_params, best_score = pso(
#     svr_fitness,
#     lb, ub,
#     swarmsize=20,     # 粒子数量
#     maxiter=50,       # 最大迭代次数
#     omega=0.75,       # 惯性权重
#     phip=1.5,         # 个体认知系数
#     phig=1.5          # 群体认知系数
# )
#
# # 4. 解析最优参数
# optimized_params = {
#     'C': best_params[0],
#     'epsilon': best_params[1],
#     'gamma': best_params[2]
# }

# 5. 最终模型训练与评估（使用5折交叉验证）
print("开始5折交叉验证...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = []

for fold, (train_index, test_index) in enumerate(kf.split(X)):

    # 2. 定义GQPSO优化的目标函数（负的交叉验证R²作为损失）
    def xgboost_fitness(params):
        learning_rate = params[0]
        n_estimators = int(params[1])
        max_depth = int(params[2])
        subsample = params[3]
        colsample_bytree = params[4]

        model = XGBRegressor(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=42,
            n_jobs=-1
        )

        # 使用5折交叉验证
        # kf = KFold(n_splits=5, shuffle=True, random_state=42)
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
    print(f"\n处理第 {fold+1}/5 折...")

    # 运行GQPSO优化
    print("开始优化超参数...")
    # best_params, best_score = pso(
    #     xgboost_fitness,
    #     lb, ub,
    #     swarmsize=20,     # 粒子数量
    #     maxiter=50,       # 最大迭代次数
    #     omega=0.75,       # 惯性权重
    #     phip=1.5,         # 个体认知系数
    #     phig=1.5          # 群体认知系数
    # )

    best_params, best_score,history = GQPSO(xgboost_fitness,len(lb),20, lb, ub,50,10000*len(lb))

    # 4. 解析最优参数
    optimized_params = {
        'learning_rate': best_params[0],

        'n_estimators': int(best_params[1]),
        'max_depth': int(best_params[2]),
        'subsample': best_params[3],
        'colsample_bytree': best_params[4]
    }

    # 划分训练集和测试集
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # 标准化处理
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    # 使用最优参数训练模型
    model = XGBRegressor(**optimized_params, n_jobs=-1, random_state=42)
    model.fit(X_train_scaled, y_train_scaled)

    # 预测与反标准化
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    # 对预测值和真实值取对数
    epsilon = 1e-10  # 避免对零取对数
    y_pred_log = np.log(y_pred + epsilon)
    y_true_log = np.log(y_test + epsilon)

    # 计算评估指标
    fold_results = {
        'mae_log': mean_absolute_error(y_true_log, y_pred_log),
        'mse_log': mean_squared_error(y_true_log, y_pred_log),
        'rmse_log': np.sqrt(mean_squared_error(y_true_log, y_pred_log)),
        'r2': r2_score(y_test, y_pred)
    }

    cv_results.append(fold_results)

    print(f"第 {fold+1} 折评估指标:")
    print(f"MAE: {fold_results['mae_log']:.4e}")
    print(f"MSE: {fold_results['mse_log']:.4e}")
    print(f"RMSE: {fold_results['rmse_log']:.4e}")
    print(f"R²: {fold_results['r2']:.4f}")

# 计算平均结果
avg_results = {
    'mae_log': np.mean([r['mae_log'] for r in cv_results]),
    'mse_log': np.mean([r['mse_log'] for r in cv_results]),
    'rmse_log': np.mean([r['rmse_log'] for r in cv_results]),
    'r2': np.mean([r['r2'] for r in cv_results])
}

print("\n优化后的超参数：")
for key, value in optimized_params.items():
    print(f"{key}: {value}")

print("\n5折交叉验证的平均评估指标：")
print(f"MAE: {avg_results['mae_log']:.4e}")
print(f"MSE: {avg_results['mse_log']:.4e}")
print(f"RMSE: {avg_results['rmse_log']:.4e}")
print(f"R²: {avg_results['r2']:.4f}")