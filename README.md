# Iris Data Poisoning Experiment with MLflow  
This project demonstrates how data poisoning affects machine learning model performance using the classic Iris dataset.  
We introduce controlled poisoning at different percentages, train a model on the corrupted data, evaluate on a clean test set, and log all results to MLflow.

---

# 📌 Project Goals
1. Load the Iris dataset (150 rows).  
2. Apply **data poisoning** to a user-defined percentage of samples.  
3. Poison **only the training set**, keeping the test set clean.  
4. Train a RandomForest model.  
5. Log metrics, parameters, artifacts, and the model to an MLflow tracking server.  
6. Study how poisoning impacts accuracy.  
7. Provide strategies to mitigate poisoning attacks.  
8. Explain how data quantity requirements change as quality degrades.

---

# 🧪 How Data Poisoning Is Performed

The script introduces corruption by **replacing feature values with random numbers**:

- We compute the number of samples to poison as:
poison_count = round(poison_fraction * total_rows)

sql
Copy code
- These rows are chosen **randomly from the training set only**.
- For each selected row, all numeric feature values (`sepal_length`, `sepal_width`, etc.) are replaced with random values drawn uniformly from:
[column_min - 1, column_max + 1]

yaml
Copy code
- Labels are **not changed**.  
This creates rows where input features are inconsistent with the true label, simulating realistic data poisoning.

---

# 🧩 Why Poison Only the Training Set?
We keep the **test set clean** so evaluation reflects how the model performs on uncorrupted data.  
Poisoning the test set would hide the true effect and make results unreliable.

---

# 📊 Validation Behavior with Poisoning

- **Low poisoning (5%)**  
The model remains fairly robust. Accuracy may drop slightly (e.g., from ~0.95 to ~0.93).

- **Moderate poisoning (10–20%)**  
Wrong patterns begin influencing the model. Misclassifications rise and confusion matrices show more overlap.

- **High poisoning (30–50%)**  
The decision boundary degrades heavily. The model may learn incorrect relationships and performance collapses.

---

# 🛡️ How to Mitigate Data Poisoning Attacks

### 1. Preventive Measures
- Limit who/what can upload training data.  
- Authenticate ingestion sources.  
- Maintain data provenance and versioning.  
- Reject data that fails schema, type, or range checks.

### 2. Detective Measures
- Apply anomaly detection (Isolation Forest, One-Class SVM).  
- Use statistical outlier filtering (IQR, z-scores).  
- Monitor shifts in feature distributions.  
- Maintain a small **gold-standard validation set** that never receives new data.

### 3. Model-Level Defenses
- Use robust algorithms (tree ensembles, robust loss functions).  
- Prune training samples with high negative influence.  
- Train ensemble models to detect suspicious variance.

### 4. Operational Controls
- Log and version all datasets.  
- Automatically flag sudden drops in validation accuracy.  
- Roll back to earlier clean datasets or models.

---

# 📈 How Data Quantity Requirements Change When Quality Drops

When data quality is reduced, the amount of usable data effectively decreases.

- If **5%** is poisoned, you effectively lose 5% of useful signal.  
- You can compensate by collecting slightly more clean data (e.g., +5–10%).

However:

- With **20–30% poisoning**, adding more data helps far less — the model starts learning wrong patterns.
- With **50% poisoning**, additional data isn’t enough unless you can identify and remove poisoned points.
- **Quality matters more than quantity**.  
Poor data quality scales very poorly — a small amount of bad data can outweigh a large amount of good data.

---

# 🚀 Running the Experiment

### 1. Start your MLflow server  
Example:
bash
mlflow server \
--host 0.0.0.0 \
--port 8100 \
--backend-store-uri sqlite:///mlflow.db \
--default-artifact-root gs://your-bucket/mlflow-artifacts \
--allowed-hosts "*" \
--cors-allowed-origins "*"
2. Run the poisoning experiment script
Example:

bash
Copy code
python train_poison_by_fraction.py \
  --data-path iris.csv \
  --poison-fraction 5 \
  --mlflow-uri http://<your-mlflow-ip>:8100 \
  --experiment-name iris_poison_experiment
You can use:

--poison-fraction 0.05 → 5%

--poison-fraction 5 → also 5%

📂 MLflow Logging
Each run logs:

poison_fraction

poison_count

train/test sizes

accuracy

per-class metrics

poisoned training CSV

confusion matrix

run report (report.txt)

the trained RandomForest model

All accessible at:

arduino
Copy code
http://your-mlflow-ip:8100
