# HW2 五指起点与迭代指令记录（数据挖掘完整流程）

> 对应《人工智能程序设计与实践》HW2 评分要求：先定终点草图，再用五指指令跑通“业务问题 → 预处理 → 双模型/三线联动 → 多维评估 → 业务建议”，完整留存关键提示词原文、修正点与人工核验过程。

## 一、五指起点完整指令（V1）

```text
【角色（拇指）】
你是一名银行零售部数字化风控与经营分析团队的编程助手，精通 Python、pandas、scikit-learn 和 matplotlib，输出清晰可复现的中文代码、中文图表和面向业务经理的分析报告。

【背景（食指）】
我要面向“银行零售部经理”完成一份零售银行客户违约风险识别、客户分群画像与交易异常协同分析报告。手上有两份教学演示虚构数据（只读不改，运行前核验 SHA-256）：
1. data/bank_customers.csv（200 户零售客户 × 12 列：含 customer_id、age [8缺失]、gender、city [5缺失]、account_age_months、product_count、balance、avg_monthly_spend、loan_flag、overdue_count、is_default [违约标签，30 户占 15.0%]、risk_level）；
2. data/transactions.csv（1,060 笔半年交易流水 × 8 列）。

⚠️ 红线与暗桩纪律：
- transactions.csv 的 is_fraud 列为课程评估暗桩，全程严格禁读、禁用作特征或标签（代码中必须用 usecols 白名单物理屏蔽并加断言）；
- 有监督违约分类模型严禁放入编号列 customer_id 与事后泄露列 risk_level（防止第 7 课“满分陷阱”）；
- 两表按 customer_id 合并前必须先在交易表聚合为客户级统计，杜绝一对多重复计数。

【任务（中指）】
请编写单一可复现脚本 src/mining_pipeline.py，按完整数据挖掘故事线依次完成：
1. 数据体检与预处理：SHA-256 核验、暗桩屏蔽、缺失值安全填补（分类模型中用 SimpleImputer 放进 Pipeline 仅拟合训练集防穿越）、衍生客户级交易特征（半年笔数/金额/晚间占比）；
2. 分支 A（双有监督模型对比）：决策树（DecisionTreeClassifier, max_depth=4） vs 标准化逻辑回归（StandardScaler + LogisticRegression, class_weight="balanced"），70/30 分层切分 + 5 折分层交叉验证，对比“全预测不违约”85% 基线准确率，输出 Accuracy / Precision / Recall / F1 / ROC-AUC / PR-AUC / 混淆矩阵，并做 max_depth=1..8 深度扫描诊断过拟合；
3. 分支 B（无监督分群）：对 balance / avg_monthly_spend / product_count / overdue_count 经 StandardScaler 标准化后跑 KMeans（k=1..9 肘部法 SSE + 轮廓系数选 k=4），并同步对照“未标准化聚类”计算 ARI 量化量纲陷阱；给出四群原量纲均值、中文业务命名与各簇违约率；
4. 分支 C（无监督流水异常检测 + 三线会师）：基于非暗桩交易特征（amount, txn_hour, daily_cnt）标准化后跑 LOF(n_neighbors=20)，输出 97%/98.5%/99.5% 阈值天平并导出 98.5 分位可疑名单，再将异常客户映射回 KMeans 客户分群实现三线会师；
5. 自动生成终点草图（docs/deliverable_sketch.png）、4 张 150 dpi 高清中文结果图（outputs/fig1~fig4.png，全图底部标注“教学演示虚构数据”）及汇总 JSON（outputs/metrics_summary.json）。

【约束（无名指）】
- 所有随机过程锁定 random_state=42，KMeans 显式指定 n_init=10；
- 图表分辨率 150 dpi，系统中文字体正常显示无乱码、无负号方框、无文字遮挡；
- 每张图与结果表必须注明“教学演示虚构数据”；
- 结论与建议严格控制在 3 行以内，以面向“银行零售部经理”的业务口吻撰写。

【验证（小拇指）】
跑通后请自查并核对：① is_fraud 断言未读、risk_level 未入特征；② 测试集基线准确率 = 85.0%（n=60 含 9 户违约），双模型违约召回率均显著高于基线 0%；③ 标准化 vs 未标准化 KMeans 的 ARI 接近 0（证明量纲陷阱真实存在）；④ 逐图肉眼核查 4 张 PNG 与草图无文字重叠或截断。
```

## 二、迭代修正与人工核验摘要（V1 → V2）

1. **预处理防穿越加固**：将中位数缺失值填补（`SimpleImputer`）与 `StandardScaler` 全部封装进 `sklearn.pipeline.Pipeline`，确保 70/30 切分和 5 折交叉验证中绝不泄露测试折/验证折统计量。
2. **图表逐张目视核验**：生成 4 张结果图与 1 张设计草图后逐张打开检查中文字体、图例位置、数值标注与页脚“教学演示虚构数据”水印；如发现文字碰擦或边界截断立即调参重出。
3. **跨数据口吻对账**：将双分类模型、KMeans 四群违约率与 LOF 98.5% 异常户分布全部对齐至 `outputs/metrics_summary.json` 原始输出，杜绝拍脑袋编数或夸大模拟数据外推范围。
