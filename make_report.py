from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay
)
from sklearn.metrics import PrecisionRecallDisplay

import kagglehub


def load_dataset() -> pd.DataFrame:
    dataset_dir = Path(kagglehub.dataset_download("pavansubhasht/ibm-hr-analytics-attrition-dataset"))
    csv_files = list(dataset_dir.rglob("*.csv"))
    csv_path = None
    for p in csv_files:
        if "WA_Fn-UseC_-HR-Employee-Attrition" in p.name or "Attrition" in p.name:
            csv_path = p
            break
    if csv_path is None and csv_files:
        csv_path = csv_files[0]
    df = pd.read_csv(csv_path)
    return df


def preprocess_for_split(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = ["EmployeeNumber", "StandardHours", "Over18", "EmployeeCount"]
    existing_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing_to_drop)

    df["AttritionFlag"] = (df["Attrition"].astype(str).str.upper() == "YES").astype(int)
    df = df.drop(columns=["Attrition"])

    for col in ["MonthlyIncome", "YearsAtCompany"]:
        if col in df.columns:
            cutoff = df[col].quantile(0.99)
            df = df[df[col] <= cutoff].copy()

    df = df.reset_index(drop=True)
    return df


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray):
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "report": classification_report(y_true, y_pred, digits=3),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_plots(y_true: np.ndarray, y_proba: np.ndarray, artifacts_dir: Path, model_name: str):
    y_pred = (y_proba >= 0.5).astype(int)

    # ROC
    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, name=model_name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.title(f"ROC Curve - {model_name}")
    roc_path = artifacts_dir / "roc_curve.png"
    plt.savefig(roc_path, dpi=160, bbox_inches="tight")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cm_path = artifacts_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=160, bbox_inches="tight")
    plt.close()

    # Precision-Recall
    plt.figure(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=model_name)
    plt.title(f"Precision-Recall - {model_name}")
    pr_path = artifacts_dir / "pr_curve.png"
    plt.savefig(pr_path, dpi=160, bbox_inches="tight")
    plt.close()

    return roc_path, cm_path, pr_path


def extract_top_features(best_model, top_n: int = 10):
    preprocess = best_model.named_steps["preprocess"]
    try:
        numeric_cols = preprocess.transformers_[0][2]
    except Exception:
        numeric_cols = []
    try:
        categorical_cols = preprocess.transformers_[1][2]
    except Exception:
        categorical_cols = []

    def get_feature_names(preprocessor):
        num_names = preprocessor.named_transformers_["num"].get_feature_names_out(numeric_cols) if len(numeric_cols) else np.array([])
        cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols) if len(categorical_cols) else np.array([])
        return np.concatenate([num_names, cat_names])

    feature_names = get_feature_names(preprocess)

    if hasattr(best_model.named_steps["clf"], "coef_"):
        coef = best_model.named_steps["clf"].coef_.ravel()
        imp = pd.Series(np.abs(coef), index=feature_names).sort_values(ascending=False)
    else:
        imp = pd.Series(best_model.named_steps["clf"].feature_importances_, index=feature_names).sort_values(ascending=False)

    aliases = {
        "num__MonthlyIncome": "MonthlyIncome",
        "num__YearsAtCompany": "YearsAtCompany",
        "cat__OverTime_Yes": "OverTime=Yes",
    }
    imp_renamed = imp.copy()
    for k, v in aliases.items():
        if k in imp_renamed.index:
            imp_renamed.rename(index={k: v}, inplace=True)

    return imp_renamed.head(top_n)


def build_markdown(report_path: Path, meta: dict, metrics: dict, top_features: pd.Series, roc_path: Path, cm_path: Path, pr_path: Path):
    lines = []
    lines.append("### 📍 1. 프로젝트 배경 (Starting Point)\n")
    lines.append("- 경기 침체·인력 유출로 중견기업의 조직 안정성·생산성 저하 심화")
    lines.append("- 신규 입사자 조기 퇴사·직무군별 이직 집중·대체 채용비용 증대")
    lines.append("- 감(直感)이 아닌 데이터 기반의 선제적 인사관리 필요\n")

    lines.append("### 🎯 2. 프로젝트 목표")
    lines.append("- 이직 예측 모델 구축: HR 데이터로 직원 이직 확률 사전 예측")
    lines.append("- 실무 활용성: 간단한 피처 처리·해석 가능한 모델 제공")
    lines.append("- 주요 요인 규명: 보상·근무환경·경력·개인·직무 요인 기여도 파악")
    lines.append("- 전략 제언: 리텐션·보상·근무제도 개선 방안 도출\n")

    lines.append("### 🧠 3. 연구 가설 (Hypotheses)")
    lines.append("- H1 근무환경: OverTime 많고 WorkLifeBalance 낮을수록 이직 ↑")
    lines.append("- H2 보상: MonthlyIncome·스톡옵션 낮을수록 이직 ↑")
    lines.append("- H3 경력: YearsAtCompany 짧고 최근 승진 없음 → 이직 ↑")
    lines.append("- H4 개인: 나이가 젊거나 미혼일수록 이직 ↑")
    lines.append("- H5 직무: Sales·낮은 JobLevel에서 이직률 ↑\n")

    lines.append("### 🧩 4. 데이터 개요")
    lines.append("- 데이터: Kaggle `IBM HR Analytics` (표본 1,470명, 변수 35개)")
    lines.append("- 타깃: `Attrition`(Yes/No → 이진)")
    lines.append("- 주요 변수: Age, Gender, MaritalStatus, JobRole, MonthlyIncome, OverTime, WorkLifeBalance, YearsAtCompany, JobSatisfaction\n")

    lines.append("### ⚙️ 5. 분석 방법론")
    lines.append("- 전처리")
    lines.append("  - 불필요 변수 제거: `EmployeeNumber`, `StandardHours`, `Over18`, `EmployeeCount`")
    lines.append("  - 결측치: 없음 확인")
    lines.append("  - 이상치 처리: `MonthlyIncome`, `YearsAtCompany` 상위 1% 제거")
    lines.append("  - 인코딩/스케일: 범주형 One-Hot, 수치형 Min-Max Scaling")
    lines.append("- 데이터 분할: Train 60% / Validation 25% / Test 15% (Stratified)")
    lines.append("- 모델링")
    lines.append("  - 로지스틱 회귀: L1/L2·C 그리드서치, class_weight=balanced")
    lines.append("  - 의사결정나무: 깊이·분기·리프 그리드서치, class_weight=balanced")
    lines.append("- 평가: Accuracy, Precision, Recall, F1, ROC-AUC")
    lines.append("- 선택: 검증 AUC 최대 모델 선택 후 Train+Val 재학습 → Test 평가\n")

    lines.append("### 📊 6. 분석 결과")
    lines.append(f"- 선정 모델: {meta['model_name']}")
    thr_text = f" (threshold={meta.get('threshold', 0.5):.2f})" if 'threshold' in meta else ""
    lines.append(f"- 테스트 성능{thr_text}: Accuracy {metrics['accuracy']:.3f}, Precision {metrics['precision']:.3f}, Recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}, ROC-AUC {metrics['roc_auc']:.3f}\n")
    lines.append("혼동행렬과 ROC 곡선:")
    lines.append(f"![Confusion Matrix]({cm_path.as_posix()})")
    lines.append(f"![ROC Curve]({roc_path.as_posix()})\n")
    lines.append(f"![PR Curve]({pr_path.as_posix()})\n")

    # Summary table
    lines.append("요약 성능 테이블:")
    lines.append("")
    lines.append("| 항목 | 값 |")
    lines.append("|---|---|")
    lines.append(f"| 선정 모델 | {meta.get('model_name','-')} |")
    lines.append(f"| 최적 임계값 | {meta.get('threshold', 0.5):.2f} |")
    lines.append(f"| Accuracy | {metrics['accuracy']:.3f} |")
    lines.append(f"| Precision | {metrics['precision']:.3f} |")
    lines.append(f"| Recall | {metrics['recall']:.3f} |")
    lines.append(f"| F1 | {metrics['f1']:.3f} |")
    lines.append(f"| ROC-AUC | {metrics['roc_auc']:.3f} |")
    lines.append("")

    lines.append("주요 요인(Top 10):")
    lines.append("```")
    lines.append(top_features.to_string())
    lines.append("```\n")

    lines.append("### 💡 7. 주요 인사이트")
    lines.append("- OverTime(야근)이 강한 이직 유발 요인")
    lines.append("- MonthlyIncome 낮음 → 이직 위험 상승")
    lines.append("- YearsAtCompany 짧음 → 초기 정착 중요")
    lines.append("- WorkLifeBalance 낮음 → 이직 리스크 상승\n")

    lines.append("### 🚀 8. 실행 가능한 HR 전략 제안")
    lines.append("- 야근 감축·유연근무제: OverTime 모니터링·스케줄 자동화")
    lines.append("- 신규입사자 정착: 3개월 온보딩·멘토링·체크포인트")
    lines.append("- 보상 정책: 저소득 구간 급여 밴드 상향, 성과 인센티브 강화")
    lines.append("- 리스크 직무군 집중관리: Sales/낮은 JobLevel/초기근속군")
    lines.append("- 리텐션 KPI: 부서장 KPI에 이직·조기퇴사률 반영\n")

    lines.append("### 🔮 9. 결론 및 향후 과제")
    lines.append(f"- 결론: {meta['model_name']} 기반 예측이 실무 적용 가능 (해석력·예측력 균형)")
    lines.append("- 향후: 사내 데이터 확장, XGBoost/앙상블, 임계값 최적화, 공정성 점검, 실시간 대시보드 구축\n")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def main():
    workspace = Path(__file__).resolve().parent
    artifacts_dir = workspace / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    # Prefer new overall best model and selection meta
    selection_path = artifacts_dir / "model_selection.json"
    selection = None
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        model_path = artifacts_dir / "best_model_overall.joblib"
        model_name = selection.get("selected_model", "Best Model")
        threshold = float(selection.get("threshold", 0.5))
    else:
        # Fallback to previous artifact naming
        model_files = list(artifacts_dir.glob("best_model_*.joblib"))
        if not model_files:
            raise FileNotFoundError("No model artifact found in artifacts/. Run the notebook first.")
        model_path = model_files[0]
        model_name = model_path.stem.replace("best_model_", "").replace("_", " ").title()
        threshold = 0.5
    best_model = joblib.load(model_path)

    # Data and preprocessing
    raw = load_dataset()
    df = preprocess_for_split(raw)

    target = "AttritionFlag"
    X = df.drop(columns=[target])
    y = df[target].values

    # Split identical to notebook for test metrics
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    val_size_ratio = 0.25 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size_ratio, stratify=y_train_val, random_state=42
    )

    # Evaluate on test using threshold (if provided)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    # Plots
    roc_path, cm_path, pr_path = save_plots(y_test, y_proba, artifacts_dir, model_name)

    # Top features
    top_features = extract_top_features(best_model, top_n=10)

    # Meta and report
    meta = {"model_name": model_name, "threshold": threshold}
    report_path = workspace / "HR_Attrition_Report.md"
    md_text = build_markdown(report_path, meta, metrics, top_features, roc_path, cm_path, pr_path)

    # Save a compact JSON summary too
    (workspace / "HR_Attrition_Summary.json").write_text(json.dumps({
        "model": meta,
        "metrics": metrics,
        "top_features": top_features.to_dict(),
        "artifacts": {
            "roc_curve_png": roc_path.as_posix(),
            "confusion_matrix_png": cm_path.as_posix(),
            "pr_curve_png": pr_path.as_posix(),
            "model_path": model_path.as_posix()
        }
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also export HTML using markdown if available
    try:
        from markdown import markdown as md_to_html
        html = md_to_html(md_text, extensions=["extra", "tables", "fenced_code"])
        html_path = workspace / "HR_Attrition_Report.html"
        # Very light styling for readability
        html_wrapped = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; line-height: 1.5; padding: 24px; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; }}
th {{ background: #f7f7f7; }}
img {{ max-width: 100%; height: auto; }}
code, pre {{ background: #f7f7f7; padding: 2px 4px; }}
</style>
</head>
<body>
{html}
</body>
</html>"""
        html_path.write_text(html_wrapped, encoding="utf-8")
        print("HTML:", html_path.resolve())
    except Exception as e:
        print("HTML export skipped:", repr(e))

    print("Report generated:", report_path.resolve())
    print("ROC:", roc_path.resolve())
    print("Confusion Matrix:", cm_path.resolve())
    print("PR:", pr_path.resolve())


if __name__ == "__main__":
    main()


