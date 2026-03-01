
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import os
import sys

python_exe = sys.executable
print(f"[*] Using Python executable: {python_exe}")

os.environ['PYSPARK_PYTHON'] = python_exe
os.environ['PYSPARK_DRIVER_PYTHON'] = python_exe
os.environ['SPARK_HOME'] = os.path.join(os.path.dirname(python_exe), '..', '..', 'site-packages', 'pyspark')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("[*] Starting Fraud Detection Pipeline...")

csv_files = [f for f in os.listdir(".") if f.endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("[!] No CSV file found in current directory!")
CSV_PATH = csv_files[0]
print(f"[+] Auto-detected CSV: {CSV_PATH}")

use_pyspark = False

try:
    print("[*] Attempting to initialize PySpark...")
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col
    from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    
    spark = SparkSession.builder \
        .appName("FraudDetectionPySpark") \
        .master("local[*]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "10") \
        .getOrCreate()
    
    df_spark = spark.read.csv(CSV_PATH, header=True, inferSchema=True, escape='"')
    use_pyspark = True
    print("[+] PySpark initialized successfully!")
    
except Exception as e:
    print(f"[!] PySpark initialization failed: {str(e)[:100]}")
    print("[*] Falling back to Pandas-based processing...")
    use_pyspark = False

print(f"[*] Loading {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)
print(f"[+] Dataset shape: {df.shape}")
print(f"[+] Columns: {list(df.columns)}")

possible_fraud = ['Fraud', 'fraud', 'Class', 'class', 'label', 'target', 'isFraud', 'is_fraud']
fraud_col = next((c for c in df.columns if c in possible_fraud), None)

if fraud_col is None:
    print("[!] No fraud column detected!")
    sys.exit(1)
print(f"[+] Fraud column detected: '{fraud_col}'")

print(f"\n[*] Data Overview:")
print(f"Total transactions: {len(df)}")
fraud_count = (df[fraud_col] == 1).sum()
print(f"Fraudulent transactions: {fraud_count} ({100*fraud_count/len(df):.2f}%)")
print(f"Non-fraudulent transactions: {len(df)-fraud_count}")

print("\n[*] Manual Input for Fraud Analysis:")
print("Please enter the following details for customized fraud analysis:")

try:
    transaction_id = input("Enter Transaction ID: ").strip()
    merchant_id = input("Enter Merchant ID: ").strip()
    year = input("Enter Year: ").strip()

    transaction_id = int(transaction_id) if transaction_id else None
    merchant_id = int(merchant_id) if merchant_id else None
    year = int(year) if year else None

    print(f"\n[+] Input received:")
    print(f"  Transaction ID: {transaction_id}")
    print(f"  Merchant ID: {merchant_id}")
    print(f"  Year: {year}")

    filtered_df = df.copy()

    if merchant_id is not None:
        merchant_transactions = df[df['MerchantID'] == merchant_id]
        print(f"[+] Found {len(merchant_transactions)} transactions for Merchant ID {merchant_id}")
        if len(merchant_transactions) > 0:
            merchant_fraud_rate = merchant_transactions[fraud_col].mean() * 100
            print(f"[+] Merchant fraud rate: {merchant_fraud_rate:.2f}%")

    if year is not None:
        year_transactions = df[df['Year'] == year]
        print(f"[+] Found {len(year_transactions)} transactions for Year {year}")
        if len(year_transactions) > 0:
            year_fraud_rate = year_transactions[fraud_col].mean() * 100
            print(f"[+] Year fraud rate: {year_fraud_rate:.2f}%")

    if transaction_id is not None:
        matching_rows = df[df['TransactionID'] == transaction_id]
        if not matching_rows.empty:
            actual_fraud = matching_rows[fraud_col].iloc[0]
            transaction_amount = matching_rows['Amount'].iloc[0]
            transaction_category = matching_rows['category'].iloc[0]
            print(f"[+] Transaction {transaction_id} found - Amount: ${transaction_amount:.2f}, Category: {transaction_category}, Fraud: {actual_fraud}")
        else:
            print(f"[!] Transaction {transaction_id} not found in dataset")

except ValueError as e:
    print(f"[!] Invalid input: {e}")
    transaction_id = merchant_id = year = None
except Exception as e:
    print(f"[!] Error getting input: {e}")
    transaction_id = merchant_id = year = None

print("\n[*] Generating Graph 1: Fraud Distribution (with input analysis)...")
fraud_counts = df[fraud_col].value_counts()
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
colors_fraud = ['#2ecc71', '#e74c3c']
ax1.pie(fraud_counts.values, labels=['Non-Fraud', 'Fraud'], autopct='%1.1f%%',
        colors=colors_fraud, startangle=90)
ax1.set_title('Overall Fraud Distribution', fontsize=14, fontweight='bold')

ax2.bar(['Non-Fraud', 'Fraud'], fraud_counts.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Fraud Count Comparison', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

for i, v in enumerate(fraud_counts.values):
    ax2.text(i, v + 2, str(v), ha='center', fontweight='bold')

if merchant_id is not None and len(df[df['MerchantID'] == merchant_id]) > 0:
    merchant_data = df[df['MerchantID'] == merchant_id]
    merchant_fraud = merchant_data[fraud_col].value_counts()
    ax3.bar(['Non-Fraud', 'Fraud'], merchant_fraud.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_title(f'Merchant {merchant_id} Fraud Distribution', fontsize=14, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)

    for i, v in enumerate(merchant_fraud.values):
        ax3.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
else:
    ax3.text(0.5, 0.5, 'No merchant data\navailable', ha='center', va='center', transform=ax3.transAxes, fontsize=12)
    ax3.set_title('Merchant Analysis (No Data)', fontsize=14, fontweight='bold')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)

if year is not None and len(df[df['Year'] == year]) > 0:
    year_data = df[df['Year'] == year]
    year_fraud = year_data[fraud_col].value_counts()
    ax4.bar(['Non-Fraud', 'Fraud'], year_fraud.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Count', fontsize=12)
    ax4.set_title(f'Year {year} Fraud Distribution', fontsize=14, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)

    for i, v in enumerate(year_fraud.values):
        ax4.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
else:
    ax4.text(0.5, 0.5, 'No year data\navailable', ha='center', va='center', transform=ax4.transAxes, fontsize=12)
    ax4.set_title('Year Analysis (No Data)', fontsize=14, fontweight='bold')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)

plt.tight_layout()
plt.savefig('fraud_distribution_input.png', dpi=100, bbox_inches='tight')
print("[+] Saved: fraud_distribution_input.png")
plt.show()
print("\n[*] Generating Graph 2: Amount Analysis (with input comparison)...")
if 'Amount' in df.columns:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

    df['Amount'].hist(bins=30, ax=ax1, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Transaction Amount', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Overall Amount Distribution', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    df.boxplot(column='Amount', by=fraud_col, ax=ax2)
    ax2.set_xlabel('Fraud Status', fontsize=12)
    ax2.set_ylabel('Amount', fontsize=12)
    ax2.set_title('Amount Distribution by Fraud Status', fontsize=14, fontweight='bold')
    plt.suptitle('')

    if merchant_id is not None and len(df[df['MerchantID'] == merchant_id]) > 0:
        merchant_amounts = df[df['MerchantID'] == merchant_id]
        merchant_amounts['Amount'].hist(bins=20, ax=ax3, color='lightgreen', edgecolor='black')
        ax3.set_xlabel('Transaction Amount', fontsize=12)
        ax3.set_ylabel('Frequency', fontsize=12)
        ax3.set_title(f'Merchant {merchant_id} Amount Distribution', fontsize=14, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)

        if transaction_id is not None:
            trans_data = df[df['TransactionID'] == transaction_id]
            if not trans_data.empty:
                trans_amount = trans_data['Amount'].iloc[0]
                ax3.axvline(x=trans_amount, color='red', linestyle='--', linewidth=2, label=f'Transaction {transaction_id}')
                ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No merchant data\navailable', ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Merchant Amount Analysis (No Data)', fontsize=14, fontweight='bold')

    if year is not None and len(df[df['Year'] == year]) > 0:
        year_amounts = df[df['Year'] == year]
        year_amounts['Amount'].hist(bins=20, ax=ax4, color='lightcoral', edgecolor='black')
        ax4.set_xlabel('Transaction Amount', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title(f'Year {year} Amount Distribution', fontsize=14, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No year data\navailable', ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Year Amount Analysis (No Data)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('amount_analysis_input.png', dpi=100, bbox_inches='tight')
    print("[+] Saved: amount_analysis_input.png")
    plt.show()
print("\n[*] Generating Graph 3: Transaction Comparison Dashboard...")

if transaction_id is not None:
    trans_data = df[df['TransactionID'] == transaction_id]
    if not trans_data.empty:
        trans_amount = trans_data['Amount'].iloc[0]
        trans_category = trans_data['category'].iloc[0]
        trans_merchant = trans_data['MerchantID'].iloc[0]
        trans_year = trans_data['Year'].iloc[0]
        trans_fraud = trans_data[fraud_col].iloc[0]

        amount_range = 0.1 * trans_amount 
        similar_by_amount = df[(df['Amount'] >= trans_amount - amount_range) &
                              (df['Amount'] <= trans_amount + amount_range)]

        same_merchant = df[df['MerchantID'] == trans_merchant]

        same_category = df[df['category'] == trans_category]

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

        similar_fraud = similar_by_amount[fraud_col].value_counts()
        ax1.bar(['Non-Fraud', 'Fraud'], similar_fraud.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title(f'Similar Amount Transactions (Amount: ${trans_amount:.2f})', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)

        ax1.axhline(y=1, xmin=trans_fraud*0.5, xmax=(trans_fraud+1)*0.5, color='red', linewidth=3, label='This Transaction')
        ax1.legend()

        merchant_fraud = same_merchant[fraud_col].value_counts()
        ax2.bar(['Non-Fraud', 'Fraud'], merchant_fraud.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title(f'Merchant {trans_merchant} Transactions', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        category_fraud = same_category[fraud_col].value_counts()
        ax3.bar(['Non-Fraud', 'Fraud'], category_fraud.values, color=colors_fraud, edgecolor='black', linewidth=1.5)
        ax3.set_ylabel('Count', fontsize=12)
        ax3.set_title(f'Category "{trans_category}" Transactions', fontsize=14, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)

        risk_factors = []
        if trans_fraud == 1:
            risk_factors.append("Transaction is fraudulent")
        if similar_by_amount[fraud_col].mean() > df[fraud_col].mean():
            risk_factors.append("Higher fraud rate in similar amounts")
        if same_merchant[fraud_col].mean() > df[fraud_col].mean():
            risk_factors.append("Higher fraud rate for this merchant")
        if same_category[fraud_col].mean() > df[fraud_col].mean():
            risk_factors.append("Higher fraud rate in this category")

        ax4.text(0.1, 0.9, f'Transaction {transaction_id} Risk Assessment:', fontsize=14, fontweight='bold')
        ax4.text(0.1, 0.8, f'Amount: ${trans_amount:.2f}', fontsize=12)
        ax4.text(0.1, 0.7, f'Category: {trans_category}', fontsize=12)
        ax4.text(0.1, 0.6, f'Merchant: {trans_merchant}', fontsize=12)
        ax4.text(0.1, 0.5, f'Year: {trans_year}', fontsize=12)
        ax4.text(0.1, 0.4, f'Fraud Status: {"YES" if trans_fraud == 1 else "NO"}', fontsize=12,
                color='red' if trans_fraud == 1 else 'green', fontweight='bold')

        if risk_factors:
            ax4.text(0.1, 0.3, 'Risk Factors:', fontsize=12, fontweight='bold')
            for i, factor in enumerate(risk_factors):
                ax4.text(0.1, 0.25 - i*0.05, f'• {factor}', fontsize=10)
        else:
            ax4.text(0.1, 0.3, 'No additional risk factors detected', fontsize=12, color='green')

        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        ax4.set_title('Transaction Risk Assessment', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig('transaction_comparison_dashboard.png', dpi=100, bbox_inches='tight')
        print("[+] Saved: transaction_comparison_dashboard.png")
        plt.show()
    else:
        print("[!] Transaction not found - skipping comparison dashboard")
else:
    print("[!] No transaction ID provided - skipping comparison dashboard")

print("\n[+] All customized visualizations completed!")
print("[*] Generated files:")
print("    - fraud_distribution_input.png")
print("    - amount_analysis_input.png")
if transaction_id is not None:
    print("    - transaction_comparison_dashboard.png")