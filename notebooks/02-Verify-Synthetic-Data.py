import pandas as pd
import os

print("--- Synthetic Data Verification ---")

# --- Step 1: Load our original data subset to find a wafer with a known defect ---
input_data_path = 'data/raw/LSWMD.pkl'
NUM_LOGS_TO_GENERATE = 500

def clean_failure_type(item):
    try:
        return item[0][0]
    except (IndexError, TypeError):
        return 'unknown'

df = pd.read_pickle(input_data_path)
df['failureType_str'] = df['failureType'].apply(clean_failure_type)
df['waferId'] = df['lotName'] + '_w' + df['waferIndex'].astype(int).astype(str)
df_subset = df[df['failureType_str'] != 'unknown'].head(NUM_LOGS_TO_GENERATE)

# Let's find the FIRST wafer that has a 'Center' defect
center_defect_wafer = df_subset[df_subset['failureType_str'] == 'Center'].iloc[0]
wafer_to_check_id = center_defect_wafer['waferId']

print(f"\nFound a wafer with a 'Center' defect: '{wafer_to_check_id}'")
print("According to our logic, this wafer's log should show high failures for the 'flow_rate_psi' test.")

# --- Step 2: Load the corresponding synthetic CSV log for that wafer ---
log_filename = f"{wafer_to_check_id}.csv"
log_path = os.path.join('data', 'synthetic', log_filename)

print(f"\nLoading its synthetic log file: '{log_path}'")
try:
    log_df = pd.read_csv(log_path)
    print("✅ Log file loaded successfully.")
except FileNotFoundError:
    print(f"❌ ERROR: Could not find the log file! Please check the path and filenames.")
    exit()

# --- Step 3: Analyze the failure rates in that specific log ---
print("\nAnalyzing failure rates per test type in this log...")

# Use pandas to group by the test name and calculate the failure rate
failure_rates = log_df.groupby('testName')['status'].apply(lambda x: (x == 'FAIL').sum() / len(x) * 100)
failure_rates = failure_rates.sort_values(ascending=False)

print("\n--- Verification Results ---")
print(failure_rates)
print("--------------------------\n")

# --- Step 4: Final Verdict ---
# We check if the 'flow_rate_psi' test has a failure rate > 80%
if 'flow_rate_psi' in failure_rates and failure_rates['flow_rate_psi'] > 80:
    print("✅ SUCCESS: The 'flow_rate_psi' test shows an abnormally high failure rate as intended.")
else:
    print("❌ FAILURE: The expected anomaly for 'flow_rate_psi' was not found or was too low.")