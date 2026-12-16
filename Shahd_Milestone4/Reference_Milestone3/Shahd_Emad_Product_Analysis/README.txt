
SMART RETAIL & CUSTOMER INTELLIGENCE SYSTEM

Student Name: Shahd Emad

Course: Data Mining Final Project

Dataset:
UCI Online Retail II

Student Role:
Product Analysis & Recommendations

Responsibilities:

1. Best-Selling Products Analysis.
2. Least-Selling Products Analysis.
3. Product Revenue Analysis.
4. Purchasing Patterns Analysis.
5. Product Recommendation Feature.

Data Preparation:
- Remove duplicate records.
- Exclude cancelled invoices.
- Handle missing essential values.
- Remove invalid quantities and prices.
- Exclude identified non-merchandise records
  from product sales analysis.

Product Analysis:
- Best-selling products.
- Least-selling products.
- Top revenue products.
- Most frequently ordered products.
- Products per invoice.
- Co-purchased product pairs.

Business Insights:
Five evidence-based insights extracted
from the product analysis.

Association Rules & Recommendation System:
- Baskets built per invoice (top 150 products).
- Frequent itemsets with FP-Growth and Apriori
  (same itemsets, runtime compared).
- Rules filtered by confidence >= 0.5, lift >= 1.2
  (713 rules), verified by hand on the top rule.
- recommend() function suggests products from the rules.

Tools and Libraries:
- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- OpenPyXL

How to Run:
1. Open the notebook in Google Colab.
2. Connect Google Drive.
3. Make sure the Online Retail II dataset is available.
4. Run the notebook cells in order.
5. Run the Association Rules section (Part 2) at the end.
6. Test the recommend() function.

Project Outputs:
- Excel analysis report.
- CSV analysis tables.
- Product analysis charts.
- Business insights.
- association_rules.csv, recommendation_examples.csv,
  apriori_vs_fpgrowth.csv and rules charts.
- Extra Excel sheets: Association Rules, Recommendations,
  Apriori vs FP-Growth.
