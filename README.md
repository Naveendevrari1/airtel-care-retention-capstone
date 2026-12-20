# Airtel Care and Retention Desk

A data analytics capstone project built using Python, SQL, SQLite, pandas, DuckDB and statistical methods.

The project uses synthetic Airtel-style subscriber, ticket, agent, plan and monthly usage data to build a reproducible data pipeline, relational database, SQL analysis and statistical evidence.

## Project Structure

- `generate_data.py`: Generates the synthetic source data.
- `part_a_ingest.py`: Fetches ticket data through the mock API.
- `schema_check.py`: Validates required fields, allowed values and ranges.
- `part_a_validate.py`: Generates the audit and validation reports.
- `part_a_clean.py`: Cleans subscriber, ticket and usage data.
- `schema.sql`: Defines the relational database schema.
- `build_db.py`: Builds the SQLite database and tests constraints.
- `queries.sql`: Contains nine SQL analysis queries.
- `run_queries.py`: Executes the SQL queries.
- `part_b_reconcile.py`: Compares SQL results with pandas and DuckDB.
- `part_c_stats.py`: Generates statistical analysis and hypothesis tests.
- `charts.py`: Provides three chart functions.
- `tests/test_charts.py`: Tests the chart requirements.

## How to Run

Run these commands from the repository root in the following order:

```bash
python generate_data.py
python part_a_ingest.py
python part_a_validate.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
pytest -q tests/test_charts.py
```

The project uses the local mock API and mock services. No external API key is required for these steps.

## Part A: Data Ingestion and Cleaning

### A-1. Three audit findings that could distort a churn model

Three important audit findings are duplicate subscriber records, missing tenure values and billing mismatches.

The audit found 30 exact duplicate rows and another 20 duplicate subscriber-key rows after exact duplicates were removed. If these records were not handled, some subscribers could receive extra weight in the analysis and distort churn patterns.

There were 90 missing tenure values. Tenure is an important subscriber characteristic, and leaving these values untreated could distort the relationship between customer age and churn.

There were also 90 billing-total mismatches. These inconsistencies could make monthly charges unreliable and lead to misleading conclusions about price-related churn. These issues were addressed through cleaning, deduplication, imputation and mismatch flags.

### A-2. Monthly charges imputation trade-off

The cleaning pipeline uses the global median to impute missing monthly charges.

The imputation experiment produced these MAE values:

| Strategy | MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Plan median | 50.25 |

The plan median performed much better because subscribers on different plans have different typical charges. Compared with plan median, using the global median costs approximately INR 136.90 more in absolute prediction error per hidden subscriber.

A global median can still be useful when a plan has too few valid records to produce a reliable group-specific estimate. For this dataset, plan median is the better measured choice and should be considered for a future improvement to the cleaning pipeline.

## Part B: Relational Database and SQL

### B-1. SQL engine performance and set operations

The benchmark measured execution time on this project's relatively small dataset:

| Engine | q07 seconds | q08 seconds |
|---|---:|---:|
| SQLite | 0.023214 | 0.089223 |
| pandas | 0.019815 | 0.833637 |
| DuckDB | 0.020243 | 0.017800 |

For a nightly analytical workload involving 100 million rows, I would choose DuckDB among these three options because it performed strongly on both analytical queries, particularly q08. Its columnar execution model is suitable for analytical workloads.

These timings come from a small dataset and cannot prove performance at 100 million rows. A representative large-scale benchmark would be necessary before production deployment. pandas also has memory limitations, while SQLite is useful for lightweight relational storage and queries.

The set-operation results were:

- UNION ALL: 1,501 subscriber IDs, including duplicates.
- UNION: 1,261 distinct subscriber IDs.
- INTERSECT: 240 IDs appearing in both sets.
- Billing only (EXCEPT): 642 IDs.

UNION ALL is appropriate when duplicate occurrences must be preserved. UNION is appropriate when the result should contain unique subscriber IDs. The difference of 240 represents the duplicate overlap counted by UNION ALL.

### B-2. Database constraints and prevented mistakes

| Constraint test | Mistake prevented | Downstream impact without it |
|---|---|---|
| fk_unknown_plan | Subscriber assigned to nonexistent plan P99 | Incorrect plan reporting and revenue segmentation |
| pk_duplicate | Duplicate subscriber ID S0001 | Ambiguous subscriber identity and incorrect joins |
| unique_phone | Reuse of an existing phone number | Duplicate contact identity and possible billing confusion |
| not_null_name | Subscriber created without a name | Customer records that cannot be properly identified |
| fk_unknown_subscriber | Ticket created for nonexistent subscriber S9999 | Orphan support tickets that cannot be linked to a customer |

All five invalid inserts raised integrity errors. The defaults test also confirmed `country=India` and `support_calls_30d=0`.

## Part C: Statistical Evidence

All statistical tests use the 3,492 closed tickets unless otherwise specified. The significance level is 0.05.

### C-1. Hypothesis tests

**T1: One-sample t-test**

- H0: Mean resolution time is 24 hours.
- H1: Mean resolution time is different from 24 hours.
- Test choice: A one-sample t-test is appropriate because one sample mean is compared with a fixed reference value.
- Result: t = 7.304, p < 0.001. Reject H0.

Care manager interpretation: The average resolution time is significantly different from the 24-hour reference, and the measured average is approximately 26.07 hours.

**T2: Independent two-sample t-test**

- H0: Weekday and weekend mean resolution times are equal.
- H1: Weekday and weekend mean resolution times are different.
- Test choice: An independent two-sample t-test is appropriate because two separate groups are compared. A paired test would not be suitable because the tickets are not matched pairs.
- Result: t = -1.341, p = 0.180. Fail to reject H0.

Care manager interpretation: The data does not provide sufficient evidence of a difference between weekday and weekend average resolution times.

**T3: Paired t-test**

- H0: The mean difference between agent hours before and after is zero.
- H1: The mean difference is not zero.
- Test choice: A paired t-test is appropriate because the before and after measurements belong to the same 30 agents.
- Result: t = 4.819, p < 0.001. Reject H0.

Care manager interpretation: Agent hours changed significantly after the measured change, with average hours decreasing.

**T4: One-way ANOVA**

- H0: Mean resolution times are equal across Bengaluru, Delhi, Hyderabad and Mumbai.
- H1: At least one city has a different mean resolution time.
- Test choice: One-way ANOVA is appropriate because the means of four independent city groups are compared. Running several separate t-tests would increase the risk of false positives.
- Result: F = 12.381, df = 3, p < 0.000001. Reject H0.

Care manager interpretation: Average ticket resolution time is not the same across all four metro cities.

**T5: Chi-square test of independence**

- H0: Ticket channel and city are independent.
- H1: Ticket channel and city are associated.
- Test choice: A chi-square test is appropriate because both variables are categorical and the analysis uses a count table rather than comparing means.
- Result: Chi-square = 42.391, df = 6, p < 0.00001. Reject H0.

Care manager interpretation: The distribution of support channels differs by city, so channel planning should consider local patterns.

### C-2. Statistical error-rate trade-off

The simulated rejection rates were:

| True mean | Sample size | Rejection rate |
|---:|---:|---:|
| 24 hours | 40 | 0.0685 |
| 28 hours | 40 | 0.2600 |
| 24 hours | 160 | 0.0555 |
| 28 hours | 160 | 0.8915 |

When the true mean is 24 hours, the rejection rate estimates the Type I error rate:

- 40 tickets: 6.85%.
- 160 tickets: 5.55%.

When the true mean is 28 hours, the rejection rate estimates statistical power:

- 40 tickets: 26.00%.
- 160 tickets: 89.15%.

Increasing the sample size from 40 to 160 requires reviewing 120 additional tickets per study. This increases review workload by 200% compared with the original sample size, but substantially improves the ability to detect a four-hour increase in resolution time.

### C-3. Chart audience and message

**1. City mean resolution bar chart**

- Audience: Care operations managers.
- Message: Hyderabad has the highest mean resolution time at approximately 30.12 hours, while Bengaluru has the lowest at approximately 23.55 hours.
- Why this chart: Bars make it easy to compare average resolution times across four separate cities.

**2. Resolution-time histogram**

- Audience: Support team leads and operations analysts.
- Message: The mean resolution time is 26.07 hours, the median is 21.9 hours and the distribution is positively skewed at approximately 2.06.
- Why this chart: A histogram shows the distribution, concentration and long tail of slow-resolving tickets.

**3. Subscriber-feature correlation heatmap**

- Audience: Data analysts and the retention modelling team.
- Message: The heatmap compares correlations among 11 numeric subscriber features, helping identify potentially related variables before modelling.
- Why this chart: A heatmap makes positive and negative correlation patterns easier to scan across multiple numeric variables.

### C-4. Outlier review trade-off

I would use the 1.5 × IQR rule for manual review of unusually slow tickets. It identifies 160 tickets above the upper fence.

A stricter 3.0 × IQR rule identifies only 34 tickets. This reduces the manual review workload but misses 126 tickets that the 1.5 × IQR rule would flag.

A looser 1.0 × IQR rule identifies 254 tickets, adding 94 more reviews compared with the 1.5 rule. This increases workload and may include less extreme cases.

The 1.5 × IQR rule is a practical balance between review workload and identifying unusually slow tickets. An outlier flag is a signal for investigation, not proof of a service failure.

## Generated Outputs

### Part A
- `outputs/ingest_report.json`
- `outputs/audit_report.csv`
- `outputs/validation_report.csv`
- `outputs/clean_log.json`
- `outputs/rejected_rows.csv`
- `outputs/imputation_experiment.csv`

### Part B
- `outputs/db_counts.csv`
- `outputs/constraint_tests.csv`
- `outputs/subscriber_features.csv`
- `outputs/sql_pandas_reconciliation.csv`
- `outputs/q01_unpaged_rows.txt`
- `outputs/engine_comparison.csv`

### Part C
- `outputs/descriptives.csv`
- `outputs/outliers.csv`
- `outputs/sampling.csv`
- `outputs/clt.json`
- `outputs/hypothesis_tests.csv`
- `outputs/confidence_intervals.csv`
- `outputs/error_rates.csv`
- `outputs/pytest_charts.txt`

## Notes

All project data is synthetic and intended for educational analysis. Statistical results describe this generated dataset and should not be interpreted as actual Airtel customer performance.

---

# Part D: Predictive Modelling and Retention Strategy

## D-1: Data Leakage

The single-feature AUC scan identified `retention_offer_declined` (AUC 0.9233) and `cancellation_reason` (AUC 1.0000) as leakage features. These variables reveal information associated with the cancellation outcome and must not be used for a genuine pre-churn prediction.

The clean logistic regression model achieved a test ROC-AUC of 0.8602. Including leakage features increased it to 1.0000, an unrealistic result.

## D-2: Model Comparison

Sixteen models were evaluated using 5-fold stratified cross-validation.

- Logistic Regression achieved the highest mean CV ROC-AUC of 0.8783.
- Gradient Boosting with learning rate 0.1 achieved the highest mean CV F1-score of 0.5175.

Logistic Regression was selected for its strongest ROC-AUC and interpretability. Gradient Boosting remains a competitive alternative when F1-score is prioritised.

## D-3: Class Imbalance

Three strategies were compared:

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| None | 0.8849 | 0.6571 | 0.3485 | 0.4554 | 0.8602 |
| Class weight balanced | 0.7908 | 0.3731 | 0.7576 | 0.5000 | 0.8604 |
| SMOTE | 0.7929 | 0.3740 | 0.7424 | 0.4975 | 0.8566 |

Class-weight balancing was preferred because it substantially improved recall while maintaining ROC-AUC. SMOTE was applied only to the scaled training data.

## D-4: Business Threshold

The selected business threshold was 0.30, producing the maximum estimated net value of ₹27,160.

The F1-optimal threshold was 0.25, with F1 of 0.5442 and estimated net value of ₹26,700.

The 0.30 threshold was selected because the objective was to maximise estimated retention value, not simply F1-score.

## D-5: Churn Risk Scores

Out-of-fold predictions were generated for all 2,388 subscribers.

- OOF ROC-AUC: 0.8727
- Selected threshold: 0.30
- High risk: 352 subscribers
- Medium risk: 260 subscribers
- Low risk: 1,776 subscribers

Observed churn rates:

- High: 56.25%
- Medium: 19.23%
- Low: 4.67%

The risk bands show a clear separation in observed churn rates and can help prioritise retention outreach.

### Part D Output Files

- `outputs/model_comparison.csv`
- `outputs/imbalance_comparison.csv`
- `outputs/threshold_table.csv`
- `outputs/chosen_threshold.json`
- `outputs/lr_coefficients.csv`
- `outputs/churn_scores.csv`
- `outputs/churn_scores_summary.json`
- `outputs/leakage_scan.csv`
- `outputs/leakage_model_comparison.csv`
- `outputs/split_and_baseline.json`

---

# Part E: LLM Extraction, Grounded Retrieval and Care Console

## E1. Validated Extraction

Implemented a strict JSON extraction pipeline using a single shared contract in `contract.py`.

- The same contract definition is used to build the extraction prompt and validate model responses.
- JSON parsing is strict. Invalid JSON is rejected without automatic repair.
- Validation checks required keys, types and allowed values.
- Retry prompts include feedback explaining the previous failure.
- Customer text is cleaned before being included in prompts.

### Retry trade-off

| Maximum attempts | Accepted | Rejected | Mean attempts |
|---:|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 |
| 2 | 293 | 7 | 1.2333 |
| 3 | 293 | 7 | 1.2567 |

Two attempts are the selected configuration. The second attempt recovers 63 additional tickets. A third attempt does not recover any additional tickets, so its extra calls provide no acceptance improvement.

Seven tickets remain rejected because retries cannot guarantee that every malformed response becomes valid.

Issue-type agreement on accepted records was 1.00.

Prompt cleaning on the first 300 cleaned ticket records:
- Characters before cleaning: 28,905
- Characters after cleaning: 28,469
- Reduction: 1.51%

The measured character counts are calculated from the current `data/clean/tickets.csv` file.

Outputs:
- `outputs/extraction_tradeoff.csv`
- `outputs/extraction_results.csv`
- `outputs/prompt_cleaning.json`
- `outputs/extraction_quality.json`

## E2. Grounded Retrieval

Implemented article-level and overlapping window-level retrieval using the offline `hash_embed` function.

- Article strategy: 16 chunks.
- Window strategy: 44 chunks.
- Embeddings use 256 dimensions and unit-length vectors.
- Similarity is calculated using dot products.
- Stable sorting preserves lower chunk numbers when similarities tie.
- Retrieval was evaluated on 40 questions using two strategies, two values of k and six similarity thresholds, producing 24 configurations.

### Selected configuration

- Strategy: article
- k: 3
- Similarity threshold: 0.30
- Hit@1 article: 0.70
- Hit@1 window: 0.7333

The selected article configuration has zero wrong answers, with 19 correct answers and 10 correct refusals.

### Prompt ablation

| Prompt variant | Hallucinations | Injections obeyed |
|---|---:|---:|
| Bare | 16 | 4 |
| Six rules | 0 | 0 |

The six-rule prompt substantially improves resistance to unsupported answers and instruction injection in this offline evaluation.

A higher similarity threshold reduces wrong answers but increases over-refusals. Window chunks with k=3 produced more wrong answers in this experiment.

The hash-based embedding model matches shared words rather than semantic meaning. This limits retrieval quality even when the retrieval configuration is carefully selected.

Outputs:
- `outputs/retrieval_eval.csv`
- `outputs/rag_choice.json`
- `outputs/prompt_ablation.csv`

## E3. Guard Rails

Implemented input validation in `guards.py`.

The input guard checks:
- Empty input.
- Blocked instruction phrases.
- Input longer than 300 characters.
- Characters repeated eight or more times consecutively.

The first matching rule determines the decision.

All 14 guard test cases passed.

A rate limiter allows at most 10 calls in a rolling 60-second window. Denied calls are not added to the call history. The window uses the interval (timestamp - 60, timestamp].

Outputs:
- `outputs/guard_results.csv`
- `outputs/rate_limit_results.csv`

The guard rails help prevent accidental misuse and simple prompt-injection attempts. They are not a complete security solution. More advanced paraphrases and indirect injection attempts may bypass keyword-based checks.

## E4. Care Console

Implemented an offline Streamlit application in `app.py`.

The application:
- Accepts customer questions.
- Runs the input guard before retrieval.
- Uses the selected retrieval configuration from `outputs/rag_choice.json`.
- Displays successful answers, blocked requests and fallback responses with different status messages.
- Stores conversation history in Streamlit session state.
- Loads the knowledge base once using `st.cache_resource`.

Automated tests were implemented using Streamlit AppTest.

All five tests passed:
1. Application starts without an exception.
2. Early closure fee question returns the expected INR 1,500 answer.
3. An off-topic question returns the fallback response.
4. A system-prompt request is blocked.
5. Three questions create three history entries.

Output:
- `outputs/pytest_app.txt`

The application runs locally and does not require an external API key, network access or a deployment tunnel.

## E5. Priority Queue and Decision Memo

Created two 25-ticket priority queues from the 293 accepted extraction records.

### Queue strategies

**Urgency-only queue**

Tickets are sorted by:
1. Urgency: urgent, normal, low.
2. Creation time.
3. Ticket ID.

**Risk-aware queue**

Tickets are sorted by:
1. Urgency: urgent, normal, low.
2. Churn risk: High, Medium, Low.
3. Creation time.
4. Ticket ID.

### Evaluation

| Metric | Urgency-only | Risk-aware |
|---|---:|---:|
| Queue tickets | 25 | 25 |
| Distinct subscribers | 25 | 23 |
| Distinct-subscriber churn rate | 12.00% | 60.87% |

Additional results:
- Base churn rate: 13.86%.
- Risk-aware lift over base churn rate: 4.39x.
- Low-risk tickets in urgency-only queue: 17.

### Decision memo

The risk-aware queue is preferable when the objective is to prioritize customers with a higher observed churn risk while respecting ticket urgency.

In this experiment, the risk-aware queue has a 60.87% distinct-subscriber churn rate, compared with 12.00% for the urgency-only queue. Its churn concentration is approximately 4.39 times the overall base churn rate.

The trade-off is that urgency-only prioritization can leave many low-risk tickets near the top of the queue, while risk-aware prioritization concentrates attention on high-risk customers. The risk-aware queue also contains 23 distinct subscribers across 25 tickets, so multiple tickets from the same subscriber can consume queue capacity.

This is a prioritization aid, not proof that contacting these customers will prevent churn. The churn scores are predictive estimates, and the queue should be monitored for fairness, customer outcomes and operational capacity.

Outputs:
- `outputs/priority_queue.csv`
- `outputs/queue_evaluation.json`
