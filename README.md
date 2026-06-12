## Machine Learning-Enhanced Statistical Arbitrage Engine 📊🤖

An end-to-end algorithmic pairs trading strategy that models mean-reverting asset pairs and utilizes machine learning to filter out high-risk trading regimes.

## 📐 Project Overview
This engine models the historical price relationship between corelative trading duplets like Coca-Cola (`KO`) and Pepsi (`PEP`). When the price spread widens significantly due to temporary market inefficiencies, the engine triggers a statistical arbitrage trade, betting that the relationship will revert to its historical mean.

### The Mathematics
The core strategy calculates a dynamic 30-day rolling spread and normalizes it into a Z-Score:

## z-score = (today's spread - 30 days average spread)/30 days standard deviation of the spread

* **Short Signal (Z > +2):** Sell `KO`, Buy `PEP`
* **Buy Signal (Z < -2):** Buy `KO`, Sell `PEP`
* **Exit Signal (Z = 0):** Close positions at mean reversion

### The Machine Learning Layer
To eliminate false breakouts and bull/bear traps, a **Random Forest Classifier** is trained on engineered features (Rolling Volatility and 5-Day Momentum). The AI dynamically votes to approve or block trade entries based on the predicted probability of convergence.

## 🚀 Performance & Results
* **Baseline Strategy Return:** [Insert Your Baseline Return %]
* **ML-Optimized Strategy Return:** [Insert Your ML Return %]
* **Key Finding:** The Machine Learning filter successfully sidestepped major drawdowns, improving overall risk-adjusted metrics on out-of-sample test data.

## 🛠️ Installation & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR_USERNAME/ML-Quant-Arbitrage.git](https://github.com/YOUR_USERNAME/ML-Quant-Arbitrage.git)