# HW2 · 数据挖掘完整流程：零售银行客户违约风险识别、分群画像与异常协同分析

《人工智能程序设计与实践》（2026 秋）平时大作业二（`hw2-mining`）。面向**银行零售部经理**，在 200 户零售银行客户与 1,060 笔半年交易流水（教学演示虚构数据）上完成“业务问题 → 预处理 → 双监督模型对比 + 无监督分群 + 异常检测三线联动 → 多维评估 → 业务建议”完整可复现闭环。

> **合规声明**：全项目数据为**教学演示虚构数据**，原始 CSV 字节未修改并做 SHA-256 校验；交易表暗桩列 `is_fraud` 通过字段白名单物理屏蔽、全程禁读禁用；分类模型显式剔除 `customer_id` 与事后泄露列 `risk_level`。

## 仓库目录与交付物

| 文件 | 说明 |
|---|---|
| [`hw2-report.md`](hw2-report.md) | **正式分析报告**（完整覆盖：问题与目标、方法与过程、结果表图、≤3 行经理建议、局限与改进、AI 使用记录、学术诚信声明） |
| [`src/mining_pipeline.py`](src/mining_pipeline.py) | 一键可复现数据挖掘主脚本（预处理、决策树 vs 逻辑回归、KMeans 分群、LOF 异常检测与全部出图） |
| [`prompts/hw2_five_finger_prompt.md`](prompts/hw2_five_finger_prompt.md) | 五指起点指令全文与迭代核验留痕 |
| [`docs/handdrawn_sketch.jpg`](docs/handdrawn_sketch.jpg) | **亲手纸笔设计草图照片**（另附电子流程图 [`docs/deliverable_sketch.png`](docs/deliverable_sketch.png)） |
| [`outputs/`](outputs/) | 4 张 150 dpi 中文高清结果图（`fig1`–`fig4`）、完整指标 JSON（`metrics_summary.json`）及 98.5% 预警名单（`suspicious_transactions_top.csv`） |
| [`data/`](data/) | 原始只读数据 `bank_customers.csv`、`transactions.csv` |

## 一键复现

验证环境：Python 3（`pandas`、`numpy`、`scikit-learn`、`matplotlib`）。

```bash
python -m pip install -r requirements.txt
python src/mining_pipeline.py
```

## 核心结果速览（教学演示虚构数据）

- **双分类模型对比（基线准确率 85.0% / 违约召回 0%）**：测试集上决策树（`depth=4`）与平衡权重逻辑回归违约召回率均达 **88.89%（8/9）**；5 折分层交叉验证下**逻辑回归在违约召回（83.33% vs 66.67%）与 ROC-AUC（0.9608 vs 0.8730）上显著更稳健**。
- **KMeans 客户分群（k=4，标准化 vs 未标准化 ARI = 0.0063）**：自动分离出**簇 2「高余额高逾期警示群」（20 户，违约率 80.0%，独占全行 53.3% 违约）**与**簇 3「多产品低逾期核心群」（70 户，违约率 0.0%）**。
- **LOF 流水异常检测与三线会师**：98.5% 旗舰阈值（LOF ≥ 2.90）仅复核 **16 笔（1.51%）**交易即可覆盖全行 **22.29%** 交易额及全部 **15 笔凌晨 01–04 时大额线上交易**；且异常客户广泛分布于四个客群（含 0% 违约的簇 3 优质户 4 人），提示信用风控与交易反欺诈必须分轨并控。

详见完整正式报告：[`hw2-report.md`](hw2-report.md)。
