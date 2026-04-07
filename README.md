# Product Recommender with Bayesian Personalised Ranking (BPR)

A collaborative filtering recommender system built on the [UCI Online Retail II dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II), using **Bayesian Personalised Ranking (BPR)** — an implicit feedback optimisation framework that learns user preferences by ranking purchased items above unobserved ones.

The project explores two training strategies: vanilla BPR and **SVD-warm-started BPR**, comparing how initialising latent factors with matrix factorisation priors affects ranking quality.

---

## 📌 Problem Statement

Most real-world recommendation scenarios deal with **implicit feedback** — purchase histories, clicks, views — rather than explicit ratings. Standard matrix factorisation treats missing interactions as negative signals, which is often incorrect.

BPR addresses this by framing the task as pairwise ranking: for each user, a purchased item should rank higher than a randomly sampled unobserved one. This makes it well-suited for retail and e-commerce settings where all we know is what a customer bought.

---

## 🗂 Dataset

**Online Retail II** — Transactional data from a UK-based online retailer (2009–2011).

| Field | Description |
|---|---|
| `Customer ID` | Unique customer identifier |
| `StockCode` | Product/item identifier |
| `Description` | Product name |
| `Quantity` | Units purchased per transaction |
| `InvoiceDate` | Date and time of purchase |
| `Price` | Unit price (GBP) |
| `Country` | Customer country |

After preprocessing, the working dataset contains **525,461 transactions**, **85,442 unique users**, and **4,519 unique items**. Interaction data is binarised (`observed = 1`) to reflect implicit purchase signals.

---

## ⚙️ Methodology

### 1. Baseline BPR
- Binarise purchase events into an implicit user–item interaction matrix
- Split data 75/25 (train/test) using random splitting
- Train BPR via the [Cornac](https://cornac.preferred.ai/) library with:
  - `k = 200` latent factors
  - `max_iter = 50` epochs
  - `learning_rate = 0.01`, `lambda_reg = 0.001`
- Generate top-10 recommendations per user, excluding seen items

### 2. SVD-Warm-Started BPR
- Construct a sparse user–item matrix from training purchases
- Decompose with truncated SVD (`scipy.sparse.linalg.svds`, `k = 64`)
- Distribute singular values symmetrically: `U_init = U · √Σ`, `V_init = Vt.T · √Σ`
- Align SVD factor ordering to Cornac's internal user/item index maps
- Initialise BPR with these latent factors (`init_params`) and train for 100 epochs
- Observe significantly faster convergence (97.8% correct pairs vs 82.9% at epoch 50)

### 3. Matrix Factorisation Baseline (MF)
- Train Cornac's standard MF model under identical hyperparameters as a comparison point

---

## 📊 Results

| Model | MAP | NDCG@10 | Precision@10 | Recall@10 |
|---|---|---|---|---|
| BPR (vanilla) | 0.0114 | 0.0572 | 0.0376 | 0.0248 |
| BPR + SVD Init | **0.0536** | **0.1884** | **0.1175** | **0.1023** |

SVD warm-starting delivers a **~4.7× improvement in MAP** and more than **3× improvement in NDCG@10**, demonstrating that better initialisation meaningfully closes the gap between cold-start and converged performance in implicit feedback settings.

---

## 🧰 Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

| Library | Role |
|---|---|
| `cornac` | BPR and MF model implementations |
| `recommenders` | Data splitting, evaluation metrics (MAP, NDCG, Precision, Recall) |
| `scipy.sparse` | Sparse user–item matrix construction and SVD decomposition |
| `pandas` / `numpy` | Data manipulation and factor alignment |

---

## 🚀 Getting Started

### Prerequisites
Python 3.11+ recommended.

### Installation

```bash
git clone https://github.com/josephine-amponsah/bpr-recommender.git
cd bpr-recommender
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run
Open and run `bpr_recommender.ipynb` in Jupyter:

```bash
jupyter notebook bpr_recommender.ipynb
```

> **Note:** The dataset file `online_retail_II.xlsx` must be present in the root directory. Download it from the [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II).

---

## 📁 Repository Structure

```
bpr-recommender/
├── bpr_recommender.ipynb   # Main notebook: EDA, BPR, SVD-BPR, MF, evaluation
├── online_retail_II.xlsx   # Source dataset (UCI Online Retail II)
└── requirements.txt        # Python dependencies
```

---

## 🔑 Key Takeaways

- **Implicit feedback** requires pairwise ranking objectives rather than standard regression — BPR is a principled choice for purchase data.
- **Warm-starting with SVD** dramatically improves BPR convergence and ranking quality by providing semantically meaningful initial latent representations.
- The improvement is especially pronounced for sparse interactions, where random initialisation leads to slow, suboptimal convergence.

---

## 📬 Author

**Josephine Amponsah Baah** — Data Scientist  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/josephine-amponsah-baah)  
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/josephine-amponsah)  
[![Medium](https://img.shields.io/badge/Medium-000000?style=flat&logo=medium&logoColor=white)](https://medium.com/@josephine-amponsah)