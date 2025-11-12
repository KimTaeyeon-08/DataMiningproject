### 📍 1. 프로젝트 배경 (Starting Point)

- 경기 침체·인력 유출로 중견기업의 조직 안정성·생산성 저하 심화
- 신규 입사자 조기 퇴사·직무군별 이직 집중·대체 채용비용 증대
- 감(直感)이 아닌 데이터 기반의 선제적 인사관리 필요

### 🎯 2. 프로젝트 목표
- 이직 예측 모델 구축: HR 데이터로 직원 이직 확률 사전 예측
- 실무 활용성: 간단한 피처 처리·해석 가능한 모델 제공
- 주요 요인 규명: 보상·근무환경·경력·개인·직무 요인 기여도 파악
- 전략 제언: 리텐션·보상·근무제도 개선 방안 도출

### 🧠 3. 연구 가설 (Hypotheses)
- H1 근무환경: OverTime 많고 WorkLifeBalance 낮을수록 이직 ↑
- H2 보상: MonthlyIncome·스톡옵션 낮을수록 이직 ↑
- H3 경력: YearsAtCompany 짧고 최근 승진 없음 → 이직 ↑
- H4 개인: 나이가 젊거나 미혼일수록 이직 ↑
- H5 직무: Sales·낮은 JobLevel에서 이직률 ↑

### 🧩 4. 데이터 개요
- 데이터: Kaggle `IBM HR Analytics` (표본 1,470명, 변수 35개)
- 타깃: `Attrition`(Yes/No → 이진)
- 주요 변수: Age, Gender, MaritalStatus, JobRole, MonthlyIncome, OverTime, WorkLifeBalance, YearsAtCompany, JobSatisfaction

### ⚙️ 5. 분석 방법론
- 전처리
  - 불필요 변수 제거: `EmployeeNumber`, `StandardHours`, `Over18`, `EmployeeCount`
  - 결측치: 없음 확인
  - 이상치 처리: `MonthlyIncome`, `YearsAtCompany` 상위 1% 제거
  - 인코딩/스케일: 범주형 One-Hot, 수치형 Min-Max Scaling
- 데이터 분할: Train 60% / Validation 25% / Test 15% (Stratified)
- 모델링
  - 로지스틱 회귀: L1/L2·C 그리드서치, class_weight=balanced
  - 의사결정나무: 깊이·분기·리프 그리드서치, class_weight=balanced
- 평가: Accuracy, Precision, Recall, F1, ROC-AUC
- 선택: 검증 AUC 최대 모델 선택 후 Train+Val 재학습 → Test 평가

### 📊 6. 분석 결과
- 선정 모델: Logistic Regression
- 테스트 성능 (threshold=0.65): Accuracy 0.856, Precision 0.548, Recall 0.657, F1 0.597, ROC-AUC 0.849

혼동행렬과 ROC 곡선:
![Confusion Matrix](/Users/taeyeonkim/Desktop/IBM Test/artifacts/confusion_matrix.png)
![ROC Curve](/Users/taeyeonkim/Desktop/IBM Test/artifacts/roc_curve.png)

![PR Curve](/Users/taeyeonkim/Desktop/IBM Test/artifacts/pr_curve.png)

요약 성능 테이블:

| 항목 | 값 |
|---|---|
| 선정 모델 | Logistic Regression |
| 최적 임계값 | 0.65 |
| Accuracy | 0.856 |
| Precision | 0.548 |
| Recall | 0.657 |
| F1 | 0.597 |
| ROC-AUC | 0.849 |

주요 요인(Top 10):
```
YearsSinceLastPromotion             1.855406
YearsWithCurrManager                1.721545
JobRole_Research Director           1.489884
YearsInCurrentRole                  1.315000
NumCompaniesWorked                  1.262584
OverTime_Yes                        1.259402
JobInvolvement                      1.248839
TotalWorkingYears                   1.158059
YearsAtCompany                      1.123367
BusinessTravel_Travel_Frequently    1.115311
```

### 💡 7. 주요 인사이트
- OverTime(야근)이 강한 이직 유발 요인
- MonthlyIncome 낮음 → 이직 위험 상승
- YearsAtCompany 짧음 → 초기 정착 중요
- WorkLifeBalance 낮음 → 이직 리스크 상승

### 🚀 8. 실행 가능한 HR 전략 제안
- 야근 감축·유연근무제: OverTime 모니터링·스케줄 자동화
- 신규입사자 정착: 3개월 온보딩·멘토링·체크포인트
- 보상 정책: 저소득 구간 급여 밴드 상향, 성과 인센티브 강화
- 리스크 직무군 집중관리: Sales/낮은 JobLevel/초기근속군
- 리텐션 KPI: 부서장 KPI에 이직·조기퇴사률 반영

### 🔮 9. 결론 및 향후 과제
- 결론: Logistic Regression 기반 예측이 실무 적용 가능 (해석력·예측력 균형)
- 향후: 사내 데이터 확장, XGBoost/앙상블, 임계값 최적화, 공정성 점검, 실시간 대시보드 구축
