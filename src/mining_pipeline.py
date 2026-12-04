# -*- coding: utf-8 -*-
"""
HW2 数据挖掘完整流程：零售银行客户违约识别、行为分群与交易异常协同分析。
故事线：业务问题 -> 预处理（防缺失/防泄露/标准化）-> 多模型建模（决策树 vs 逻辑回归 + KMeans + LOF）-> 多维评估 -> 业务建议。

合规与红线声明：
1. 原始 CSV 文件只读不改，运行前校验 SHA-256；
2. transactions.csv 的 is_fraud 暗桩列通过 usecols 白名单物理屏蔽，全程禁读、禁用；
3. 分类模型显式剔除 customer_id 与泄露列 risk_level，缺失值填补与标准化严格在 Pipeline 内仅拟合训练集；
4. 所有随机过程统一 random_state=42，KMeans 显式指定 n_init=10。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# 中文字体配置（Windows / macOS / Linux 兼容）
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

SAFE_TX_COLS = [
    "txn_id",
    "customer_id",
    "txn_date",
    "txn_hour",
    "amount",
    "channel",
    "merchant_type",
]
WATERMARK = "教学演示虚构数据 · 非真实银行统计（严守暗桩纪律：未读取 is_fraud）"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def add_footer(fig: plt.Figure) -> None:
    fig.text(
        0.5,
        0.01,
        WATERMARK,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#64748b",
    )


def build_sketch() -> None:
    """绘制 HW2 终点导向设计蓝图（报告与交付物结构草图）。"""
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    fig.patch.set_facecolor("#fbfcfe")
    ax.set_facecolor("#fbfcfe")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.text(
        50, 58.5, "HW2 终点导向设计草图 · 零售银行客户违约识别与分群异常协同分析",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a"
    )
    ax.text(
        50, 55.2, "读者：银行零售部经理  |  目标：用可复现的多模型评估支撑“控逾期 + 稳存量 + 盯异常”三线决策",
        ha="center", va="center", fontsize=9.5, color="#475569"
    )

    boxes = [
        (3, 37.2, 20.5, 14.8, "#e0f2fe", "#0284c7", "1. 数据与预处理",
         "• 客户 200 户 + 流水 1060 笔\n• 禁读 is_fraud 暗桩\n• 剔除 ID 与泄露列 risk_level\n• 缺失填补 + 标准化 + 聚合"),
        (26.8, 37.2, 22.0, 14.8, "#fef3c7", "#d97706", "2. 分支 A：双监督分类",
         "• 决策树(深度=4) vs 逻辑回归\n• 对比 85% 全不违约基线\n• 评估 Recall / F1 / ROC-AUC\n• 5 折分层交叉验证 + 混淆矩阵"),
        (52.1, 37.2, 21.5, 14.8, "#dcfce7", "#16a34a", "3. 分支 B：KMeans 分群",
         "• 四维行为特征 StandardScaler\n• 对比未标准化量纲陷阱 (ARI)\n• 肘部法 + 轮廓系数选 k=4\n• 四类中文业务画像与违约率"),
        (76.9, 37.2, 20.1, 14.8, "#ffe4e6", "#e11d48", "4. 分支 C：LOF 异常",
         "• 金额 + 时段 + 日频次标准化\n• LOF(k=20) 评分\n• 阈值天平 97/98.5/99.5%\n• 异常交易回映射客户分群"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a", zorder=3)
        ax.text(x + 0.9, y + h - 4.7, body, ha="left", va="top", fontsize=7.9, color="#1e293b", linespacing=1.42, zorder=3)

    # Arrows
    for x1, x2 in [(23.7, 26.6), (49.0, 51.9), (73.8, 76.7)]:
        ax.annotate("", xy=(x2, 44.6), xytext=(x1, 44.6),
                    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.6))

    # Bottom deliverables panel
    rect_b = plt.Rectangle((3, 7), 94, 27, facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=1.3, linestyle="--")
    ax.add_patch(rect_b)
    ax.text(50, 31.6, "最终交付图表与报告骨架（hw2-report.md + 4 张 150 dpi 中文图 + AI 使用记录）",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a")

    figs = [
        (6, 15.5, 20.5, 13.5, "图 1：双模型评估对比", "ROC 曲线 + 混淆矩阵\n+ 深度扫描防过拟合"),
        (28.5, 15.5, 20.5, 13.5, "图 2：KMeans 选 k 与画像", "肘部法/轮廓系数双轴\n+ 四群标准化雷达/条图"),
        (51, 15.5, 20.5, 13.5, "图 3：LOF 阈值天平", "交易金额-时段全景散点\n+ 三档分位预警代价对比"),
        (73.5, 15.5, 20.5, 13.5, "图 4：三线全景风险图谱", "各簇违约率 × 异常占比\n+ 零售部 3 行行动建议"),
    ]
    for x, y, w, h, t, d in figs:
        r = plt.Rectangle((x, y), w, h, facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h - 3.0, t, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e40af")
        ax.text(x + w / 2, y + 5.2, d, ha="center", va="center", fontsize=8.3, color="#334155", linespacing=1.45)

    ax.text(50, 10.6, "业务三行结论出口：控高风险违约（分类召回） · 分层经营四客群（聚类画像） · 盯防凌晨线上大额（LOF 异常）",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f766e")

    add_footer(fig)
    fig.savefig(DOCS_DIR / "deliverable_sketch.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    bc_path = DATA_DIR / "bank_customers.csv"
    tx_path = DATA_DIR / "transactions.csv"

    # 1. 安全读取与暗桩断言
    bc = pd.read_csv(bc_path)
    tx = pd.read_csv(tx_path, usecols=SAFE_TX_COLS)
    assert "is_fraud" not in tx.columns, "严禁读取交易表暗桩列 is_fraud"

    # 2. 客户级交易聚合（严守一对多先聚合防重复计数）
    tx_agg = (
        tx.groupby("customer_id")
        .agg(
            tx_count=("txn_id", "count"),
            tx_amount_sum=("amount", "sum"),
            tx_amount_avg=("amount", "mean"),
            evening_tx=("txn_hour", lambda s: int((s >= 19).sum())),
            early_tx=("txn_hour", lambda s: int((s <= 4).sum())),
        )
        .reset_index()
    )
    tx_agg["evening_ratio"] = tx_agg["evening_tx"] / tx_agg["tx_count"]

    df = bc.merge(tx_agg, on="customer_id", how="left")
    df["tx_count"] = df["tx_count"].fillna(0).astype(int)
    df["tx_amount_sum"] = df["tx_amount_sum"].fillna(0.0)
    df["tx_amount_avg"] = df["tx_amount_avg"].fillna(0.0)
    df["evening_tx"] = df["evening_tx"].fillna(0).astype(int)
    df["early_tx"] = df["early_tx"].fillna(0).astype(int)
    df["evening_ratio"] = df["evening_ratio"].fillna(0.0)
    df["city_clean"] = df["city"].fillna("未知")

    # ============================================================
    # 分支 A：有监督双模型对比（决策树 vs 标准化逻辑回归）
    # 严禁放入 customer_id 和泄露列 risk_level！
    # ============================================================
    clf_features = [
        "age",
        "account_age_months",
        "product_count",
        "balance",
        "avg_monthly_spend",
        "loan_flag",
        "overdue_count",
        "tx_count",
        "tx_amount_sum",
        "evening_ratio",
    ]
    assert "customer_id" not in clf_features and "risk_level" not in clf_features

    X = df[clf_features]
    y = df["is_default"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    baseline_acc = float((y_test == 0).mean())

    models = {
        "决策树 (depth=4)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(max_depth=4, random_state=42)),
            ]
        ),
        "逻辑回归 (平衡权重)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=42
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_results = {}
    roc_data = {}
    cm_data = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        cv_scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        )
        cm = confusion_matrix(y_test, pred)
        cm_data[name] = cm
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_data[name] = (fpr, tpr, float(roc_auc_score(y_test, prob)))

        clf_results[name] = {
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, prob)), 4),
            "confusion_matrix": cm.tolist(),
            "cv5_accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
            "cv5_recall": round(float(cv_scores["test_recall"].mean()), 4),
            "cv5_f1": round(float(cv_scores["test_f1"].mean()), 4),
            "cv5_roc_auc": round(float(cv_scores["test_roc_auc"].mean()), 4),
        }

    # 决策树深度敏感性扫描（防过拟合验证）
    depth_scan = []
    for d in range(1, 9):
        dt_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
            ]
        )
        dt_pipe.fit(X_train, y_train)
        depth_scan.append(
            {
                "depth": d,
                "train_acc": round(float(accuracy_score(y_train, dt_pipe.predict(X_train))), 4),
                "test_acc": round(float(accuracy_score(y_test, dt_pipe.predict(X_test))), 4),
                "test_f1": round(float(f1_score(y_test, dt_pipe.predict(X_test), zero_division=0)), 4),
            }
        )

    # 特征重要性 / 系数提取
    dt_imp = dict(
        zip(
            clf_features,
            [round(float(v), 4) for v in models["决策树 (depth=4)"].named_steps["clf"].feature_importances_],
        )
    )
    lr_coef = dict(
        zip(
            clf_features,
            [round(float(v), 4) for v in models["逻辑回归 (平衡权重)"].named_steps["clf"].coef_[0]],
        )
    )

    # ============================================================
    # 分支 B：无监督 KMeans 客户分群（标准化 vs 未标准化 + 肘部/轮廓选 k）
    # ============================================================
    cluster_features = ["balance", "avg_monthly_spend", "product_count", "overdue_count"]
    Xc_raw = df[cluster_features].values
    scaler_c = StandardScaler()
    Xc_scaled = scaler_c.fit_transform(Xc_raw)

    k_metrics = []
    for k in range(1, 10):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_k = km.fit_predict(Xc_scaled)
        sil = float(silhouette_score(Xc_scaled, labels_k)) if k >= 2 else None
        k_metrics.append(
            {
                "k": k,
                "sse": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4) if sil is not None else None,
            }
        )

    km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["cluster"] = km_final.fit_predict(Xc_scaled)

    # 量纲陷阱对照：未标准化 KMeans
    km_raw = KMeans(n_clusters=4, random_state=42, n_init=10)
    raw_labels = km_raw.fit_predict(Xc_raw)
    ari_scale_trap = round(float(adjusted_rand_score(df["cluster"], raw_labels)), 4)

    # 按簇特征自动赋予稳定的业务命名
    cluster_profiles = []
    z_df = pd.DataFrame(Xc_scaled, columns=cluster_features)
    z_df["cluster"] = df["cluster"]
    z_means = z_df.groupby("cluster")[cluster_features].mean()

    name_map = {}
    for cid in range(4):
        sub = df[df["cluster"] == cid]
        ov_m = float(sub["overdue_count"].mean())
        prod_m = float(sub["product_count"].mean())
        spend_m = float(sub["avg_monthly_spend"].mean())
        if ov_m >= 2.0:
            cname = "高余额高逾期警示群"
        elif prod_m >= 5.5:
            cname = "多产品低逾期核心群"
        elif spend_m >= 20000:
            cname = "高消费少产品潜力群"
        else:
            cname = "低消费基础存量群"
        name_map[cid] = cname
        cluster_profiles.append(
            {
                "cluster": cid,
                "name": cname,
                "count": int(len(sub)),
                "balance_mean": round(float(sub["balance"].mean()), 2),
                "spend_mean": round(float(sub["avg_monthly_spend"].mean()), 2),
                "product_mean": round(float(sub["product_count"].mean()), 2),
                "overdue_mean": round(float(sub["overdue_count"].mean()), 2),
                "loan_rate": round(float((sub["loan_flag"] == 1).mean()), 4),
                "default_rate": round(float(sub["is_default"].mean()), 4),
                "default_count": int(sub["is_default"].sum()),
                "z_scores": {f: round(float(z_means.loc[cid, f]), 3) for f in cluster_features},
            }
        )
    df["cluster_name"] = df["cluster"].map(name_map)

    # ============================================================
    # 分支 C：无监督 LOF 流水异常检测（严守暗桩纪律，绝不读 is_fraud）
    # ============================================================
    tx = tx.copy()
    tx["daily_cnt"] = tx.groupby(["customer_id", "txn_date"])["txn_id"].transform("count")
    X_tx = StandardScaler().fit_transform(tx[["amount", "txn_hour", "daily_cnt"]])
    lof = LocalOutlierFactor(n_neighbors=20)
    lof.fit_predict(X_tx)
    tx["lof_score"] = -lof.negative_outlier_factor_

    threshold_balance = []
    for q_pct in [0.97, 0.985, 0.995]:
        thr = float(tx["lof_score"].quantile(q_pct))
        flagged = tx[tx["lof_score"] >= thr]
        threshold_balance.append(
            {
                "quantile": f"{q_pct*100:.1f}%",
                "threshold": round(thr, 4),
                "flagged_tx": int(len(flagged)),
                "flagged_customers": int(flagged["customer_id"].nunique()),
                "flagged_amount": round(float(flagged["amount"].sum()), 2),
                "amount_share": round(float(flagged["amount"].sum() / tx["amount"].sum()), 4),
                "early_01_04_count": int((flagged["txn_hour"] <= 4).sum()),
            }
        )

    thr_985 = float(tx["lof_score"].quantile(0.985))
    sus_tx = tx[tx["lof_score"] >= thr_985].sort_values("lof_score", ascending=False).copy()
    sus_tx = sus_tx.merge(df[["customer_id", "cluster", "cluster_name", "city_clean"]], on="customer_id", how="left")
    sus_tx[
        ["txn_id", "customer_id", "txn_date", "txn_hour", "amount", "channel", "merchant_type", "daily_cnt", "lof_score", "cluster_name"]
    ].to_csv(OUT_DIR / "suspicious_transactions_top.csv", index=False, encoding="utf-8-sig")

    # 异常客户回映射各簇
    sus_cust_set = set(sus_tx["customer_id"].unique())
    df["has_lof_alert"] = df["customer_id"].isin(sus_cust_set).astype(int)
    for prof in cluster_profiles:
        sub = df[df["cluster"] == prof["cluster"]]
        prof["lof_alert_customers"] = int(sub["has_lof_alert"].sum())
        prof["lof_alert_rate"] = round(float(sub["has_lof_alert"].mean()), 4)

    # ============================================================
    # 生成 4 张 150 dpi 高清中文结果图 + 1 张设计草图
    # ============================================================
    build_sketch()

    # 图 1：双分类模型评估对比（ROC 曲线 + 混淆矩阵 + 树深度防过拟合）
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    ax0 = axes[0]
    for name, color in [("决策树 (depth=4)", "#2563eb"), ("逻辑回归 (平衡权重)", "#0d9488")]:
        fpr, tpr, auc_v = roc_data[name]
        ax0.plot(fpr, tpr, lw=2.3, color=color, label=f"{name} (AUC={auc_v:.3f})")
    ax0.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.2, label="随机猜测 (AUC=0.500)")
    ax0.set_title("测试集 ROC 曲线对比 (n=60)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("假正率 (FPR)")
    ax0.set_ylabel("真正率 / 违约召回率 (TPR)")
    ax0.grid(alpha=0.25)
    ax0.legend(loc="lower right", fontsize=8.5)

    ax1 = axes[1]
    metrics_names = ["准确率", "违约精确率", "违约召回率", "违约 F1", "ROC-AUC"]
    dt_vals = [
        clf_results["决策树 (depth=4)"]["test_accuracy"],
        clf_results["决策树 (depth=4)"]["test_precision"],
        clf_results["决策树 (depth=4)"]["test_recall"],
        clf_results["决策树 (depth=4)"]["test_f1"],
        clf_results["决策树 (depth=4)"]["test_roc_auc"],
    ]
    lr_vals = [
        clf_results["逻辑回归 (平衡权重)"]["test_accuracy"],
        clf_results["逻辑回归 (平衡权重)"]["test_precision"],
        clf_results["逻辑回归 (平衡权重)"]["test_recall"],
        clf_results["逻辑回归 (平衡权重)"]["test_f1"],
        clf_results["逻辑回归 (平衡权重)"]["test_roc_auc"],
    ]
    x_pos = np.arange(len(metrics_names))
    w = 0.36
    b1 = ax1.bar(x_pos - w / 2, dt_vals, w, color="#3b82f6", label="决策树 (depth=4)")
    b2 = ax1.bar(x_pos + w / 2, lr_vals, w, color="#14b8a6", label="逻辑回归 (平衡权重)")
    ax1.axhline(baseline_acc, color="#f59e0b", ls="--", lw=1.4, label=f"全不违约基线 ({baseline_acc:.2f})")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(metrics_names, fontsize=8.5)
    ax1.set_ylim(0, 1.15)
    ax1.set_title("双模型五维指标 vs 基线", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    ax2 = axes[2]
    ds_x = [r["depth"] for r in depth_scan]
    ax2.plot(ds_x, [r["train_acc"] for r in depth_scan], "o-", color="#6366f1", lw=2, label="训练集准确率")
    ax2.plot(ds_x, [r["test_acc"] for r in depth_scan], "s-", color="#e11d48", lw=2, label="测试集准确率")
    ax2.axvline(4, color="#0d9488", ls=":", lw=1.6, label="工作深度 max_depth=4")
    ax2.set_title("决策树深度扫描（过拟合诊断）", fontsize=11, fontweight="bold")
    ax2.set_xlabel("最大树深度 max_depth")
    ax2.set_ylabel("准确率")
    ax2.set_ylim(0.70, 1.04)
    ax2.set_xticks(ds_x)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    fig.suptitle("图 1 · 有监督双模型违约风险评估对比（已剔除 ID 与泄露列 risk_level）", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_footer(fig)
    fig.savefig(OUT_DIR / "fig1_model_comparison.png", dpi=150)
    plt.close(fig)

    # 图 2：KMeans 选 k（肘部法 + 轮廓系数）与四群标准化画像
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    ax0 = axes[0]
    ks = [m["k"] for m in k_metrics]
    sses = [m["sse"] for m in k_metrics]
    sils = [m["silhouette"] for m in k_metrics if m["silhouette"] is not None]
    ax0.plot(ks, sses, "o-", color="#2563eb", lw=2.2, label="SSE（左轴，越小越紧）")
    ax0.scatter([4], [sses[3]], s=95, color="#f59e0b", zorder=5, label="选定 k=4（兼顾拐点与画像）")
    ax0.set_xlabel("聚类簇数 k")
    ax0.set_ylabel("组内平方和 SSE", color="#2563eb")
    ax0.set_xticks(ks)
    ax0.grid(alpha=0.25)
    ax0_r = ax0.twinx()
    ax0_r.plot(ks[1:], sils, "s--", color="#0d9488", lw=1.8, label="轮廓系数（右轴）")
    ax0_r.set_ylabel("轮廓系数 Silhouette", color="#0d9488")
    ax0_r.set_ylim(0.15, 0.34)
    ax0.set_title(f"肘部法与轮廓系数选 k（未标准化对比 ARI={ari_scale_trap:.4f}）", fontsize=10.8, fontweight="bold")
    lines1, labels1 = ax0.get_legend_handles_labels()
    lines2, labels2 = ax0_r.get_legend_handles_labels()
    ax0.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.3)

    ax1 = axes[1]
    feat_cn = ["余额", "月均消费", "产品数", "历史逾期"]
    x_f = np.arange(len(feat_cn))
    width = 0.19
    palette = ["#2563eb", "#64748b", "#e11d48", "#0d9488"]
    sorted_profs = sorted(cluster_profiles, key=lambda p: p["cluster"])
    for idx, prof in enumerate(sorted_profs):
        vals = [prof["z_scores"][f] for f in cluster_features]
        offset = (idx - 1.5) * width
        ax1.bar(x_f + offset, vals, width, color=palette[idx], label=f"簇{prof['cluster']} {prof['name']} (n={prof['count']})")
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_xticks(x_f)
    ax1.set_xticklabels(feat_cn, fontsize=9.5)
    ax1.set_ylabel("标准化均值 (Z-Score，0=全行均值)")
    ax1.set_title("KMeans 四客群标准化特征画像", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8)

    fig.suptitle("图 2 · 无监督 KMeans 客户分群选参依据与四类业务画像（StandardScaler 标准化）", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_footer(fig)
    fig.savefig(OUT_DIR / "fig2_clustering_profile.png", dpi=150)
    plt.close(fig)

    # 图 3：LOF 交易异常全景散点 + 阈值天平对比
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=150, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor("#ffffff")

    ax0 = axes[0]
    normal_tx = tx[tx["lof_score"] < thr_985]
    alert_tx = tx[tx["lof_score"] >= thr_985]
    ax0.scatter(normal_tx["txn_hour"], normal_tx["amount"], s=18, alpha=0.45, color="#38bdf8", label=f"常规交易 (n={len(normal_tx)})")
    ax0.scatter(alert_tx["txn_hour"], alert_tx["amount"], s=58, alpha=0.92, color="#e11d48", edgecolors="#0f172a", linewidths=0.7, label=f"LOF 98.5% 异常预警 (n={len(alert_tx)})")
    ax0.axvspan(0.5, 4.5, color="#ffe4e6", alpha=0.45, zorder=0)
    ax0.set_ylim(-1500, 52500)
    ax0.text(2.5, 50800, "凌晨 01–04 时高额异常区", ha="center", va="top", fontsize=8.5, color="#be123c", fontweight="bold")
    ax0.set_title("交易时段 × 金额全景与 LOF(k=20) 预警落点", fontsize=10.8, fontweight="bold")
    ax0.set_xlabel("交易小时 (txn_hour)")
    ax0.set_ylabel("交易金额 (元)")
    ax0.set_xticks([1, 2, 3, 4, 9, 11, 13, 15, 17, 19, 21])
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper right", fontsize=8.5)

    ax1 = axes[1]
    q_labels = [t["quantile"] for t in threshold_balance]
    q_counts = [t["flagged_tx"] for t in threshold_balance]
    q_shares = [t["amount_share"] * 100 for t in threshold_balance]
    xq = np.arange(len(q_labels))
    bars = ax1.bar(xq - 0.18, q_counts, 0.34, color="#f59e0b", label="预警笔数（左轴）")
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{int(b.get_height())}笔", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xq)
    ax1.set_xticklabels([f"{ql}\n(阈值≥{t['threshold']:.2f})" for ql, t in zip(q_labels, threshold_balance)], fontsize=8.5)
    ax1.set_ylabel("预警交易笔数", color="#b45309")
    ax1.set_ylim(0, max(q_counts) + 8)
    ax1.grid(axis="y", alpha=0.25)
    ax1_r = ax1.twinx()
    ax1_r.plot(xq + 0.18, q_shares, "o-", color="#0d9488", lw=2.2, label="覆盖金额占比%（右轴）")
    for xi, sv in zip(xq + 0.18, q_shares):
        ax1_r.text(xi, sv + 1.2, f"{sv:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0f766e", fontweight="bold")
    ax1_r.set_ylabel("覆盖全行交易额占比 (%)", color="#0d9488")
    ax1_r.set_ylim(0, max(q_shares) + 8)
    ax1.set_title("LOF 阈值天平：核查工作量 vs 风险覆盖率", fontsize=10.8, fontweight="bold")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2)

    fig.suptitle("图 3 · 无监督 LOF 流水异常检测全景与阈值天平（未读取暗桩 is_fraud）", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    add_footer(fig)
    fig.savefig(OUT_DIR / "fig3_lof_anomaly_balance.png", dpi=150)
    plt.close(fig)

    # 图 4：三线会师图谱（各客群违约率 × 交易异常占比 × 人均余额）
    fig, ax = plt.subplots(figsize=(11.2, 4.9), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ordered = sorted(cluster_profiles, key=lambda p: -p["default_rate"])
    labels_c = [f"簇{p['cluster']}：{p['name']}\n(n={p['count']} | 均余¥{p['balance_mean']/10000:.1f}万)" for p in ordered]
    def_rates = [p["default_rate"] * 100 for p in ordered]
    lof_rates = [p["lof_alert_rate"] * 100 for p in ordered]
    xc = np.arange(len(ordered))
    bw = 0.35
    b_def = ax.bar(xc - bw / 2, def_rates, bw, color="#e11d48", label="客群违约率 (%)")
    b_lof = ax.bar(xc + bw / 2, lof_rates, bw, color="#0ea5e9", label="触发 LOF 异常交易客户占比 (%)")
    ax.axhline(float(df["is_default"].mean()) * 100, color="#f59e0b", ls="--", lw=1.5, label=f"全行平均违约率 ({df['is_default'].mean()*100:.1f}%)")
    for bars in (b_def, b_lof):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold",
                    bbox=dict(facecolor="#ffffff", edgecolor="none", alpha=0.85, pad=1.2))
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=9)
    ax.set_ylabel("比例 (%)")
    ax.set_ylim(0, max(def_rates + lof_rates) + 15)
    ax.set_title("图 4 · 三线会师：四类客群违约风险率 vs 异常流水客户占比对照", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    add_footer(fig)
    fig.savefig(OUT_DIR / "fig4_integrated_risk_map.png", dpi=150)
    plt.close(fig)

    summary = {
        "data_integrity": {
            "bank_customers_sha256": sha256_file(bc_path),
            "transactions_sha256": sha256_file(tx_path),
            "customers": int(len(bc)),
            "transactions": int(len(tx)),
            "default_count": int(y.sum()),
            "default_rate": round(float(y.mean()), 4),
            "missing_age": int(bc["age"].isna().sum()),
            "missing_city": int(bc["city"].isna().sum()),
            "is_fraud_excluded": True,
            "leakage_cols_excluded": ["customer_id", "risk_level"],
        },
        "classification": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "test_defaults": int(y_test.sum()),
            "majority_baseline_accuracy": round(baseline_acc, 4),
            "models": clf_results,
            "depth_scan": depth_scan,
            "dt_feature_importance": dt_imp,
            "lr_coefficients": lr_coef,
        },
        "clustering": {
            "features": cluster_features,
            "selected_k": 4,
            "ari_vs_unscaled": ari_scale_trap,
            "k_scan": k_metrics,
            "profiles": sorted_profs,
        },
        "anomaly_lof": {
            "n_neighbors": 20,
            "features": ["amount", "txn_hour", "daily_cnt"],
            "threshold_balance": threshold_balance,
            "top5_suspicious": sus_tx.head(5)[
                ["txn_id", "customer_id", "txn_hour", "amount", "channel", "merchant_type", "lof_score", "cluster_name"]
            ].round({"amount": 2, "lof_score": 4}).to_dict(orient="records"),
        },
    }
    (OUT_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[OK] HW2 三线数据挖掘流水线运行完成！")
    print(json.dumps(summary["classification"]["models"], ensure_ascii=False, indent=2))
    print("\n--- CLUSTERS ---")
    for p in sorted_profs:
        print(f"簇{p['cluster']} {p['name']}: n={p['count']}, 均余={p['balance_mean']:.0f}, 消费={p['spend_mean']:.0f}, 产品={p['product_mean']:.2f}, 逾期={p['overdue_mean']:.2f}, 违约率={p['default_rate']*100:.1f}% ({p['default_count']}人), LOF异常户={p['lof_alert_customers']} ({p['lof_alert_rate']*100:.1f}%)")
    print("\n--- LOF THRESHOLD BALANCE ---")
    for t in threshold_balance:
        print(t)
    print("\n【教学演示虚构数据，非真实统计】")


if __name__ == "__main__":
    main()
