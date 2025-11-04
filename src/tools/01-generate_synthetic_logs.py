import pandas as pd
import numpy as np
import os
import tqdm # A library to show progress bars for loops

print("--- Task 1.5: Synthetic Log Generation ---")

# --- 1. Configuration ---

# Define the file paths
input_data_path = 'data/raw/LSWMD.pkl'
output_dir = 'data/synthetic'
# Let's not generate 800k logs. We'll start with a smaller, manageable subset.
NUM_LOGS_TO_GENERATE = 500

# Define the "normal" operating parameters for our imaginary tests.
# Format: test_name: [mean, standard_deviation, lower_limit, upper_limit]
TEST_PARAMETERS = {
    'vth_ro_v':          [0.8, 0.05, 0.7, 0.9],
    'drive_current_ma':  [1.2, 0.1,  1.0, 1.4],
    'leakage_current_ua':[0.02,0.005,0.0, 0.05],
    'etch_uniformity':   [1.0, 0.02, 0.95,1.05],
    'flow_rate_psi':     [5.5, 0.1,  5.2, 5.8]
}

# Define which tests should fail for which defect types.
# This is the CORE LOGIC that creates the correlation.
DEFECT_TO_ANOMALY_MAP = {
    'Center':    {'test': 'flow_rate_psi',      'shift': 0.5},  # New mean will be 6.0, far above the 5.8 limit
    'Edge-Ring': {'test': 'etch_uniformity',    'shift': -0.15}, # New mean will be 0.85, far below the 0.95 limit
    'Scratch':   {'test': 'leakage_current_ua', 'shift': 0.06},  # New mean will be 0.08, far above the 0.05 limit
    # 'none' and other types will have no intentional anomalies
}

# --- 2. Data Loading and Cleaning ---

print(f"\nLoading and cleaning data from {input_data_path}...")

# Use the same robust cleaning function from our notebook
def clean_failure_type(item):
    try:
        return item[0][0]
    except (IndexError, TypeError):
        return 'unknown'

df = pd.read_pickle(input_data_path)
df['failureType_str'] = df['failureType'].apply(clean_failure_type)

# Create a unique wafer ID for easier file naming and joining later
df['waferId'] = df['lotName'] + '_w' + df['waferIndex'].astype(int).astype(str)

# Filter out unknown/bad data and create our subset
df_subset = df[df['failureType_str'] != 'unknown'].head(NUM_LOGS_TO_GENERATE)
print(f"Data loaded. Processing {len(df_subset)} wafers.")

# --- 3. Log Generation Loop ---

print(f"\nGenerating logs and saving to '{output_dir}'...")
os.makedirs(output_dir, exist_ok=True)

# tqdm adds a nice progress bar to our loop
for index, row in tqdm.tqdm(df_subset.iterrows(), total=df_subset.shape[0]):
    wafer_id = row['waferId']
    defect_type = row['failureType_str']
    wafer_map = row['waferMap'] # This is the 2D numpy array

    # Get the coordinates of all valid dies on the wafer (value is not 0)
    die_coords = np.argwhere(wafer_map != 0)
    num_dies = len(die_coords)
    
    # Start building the log for this wafer
    wafer_log_data = []

    for test_name, params in TEST_PARAMETERS.items():
        mean, std, ll, ul = params
        
        # Check if this defect type should have an anomaly for this test
        if defect_type in DEFECT_TO_ANOMALY_MAP and DEFECT_TO_ANOMALY_MAP[defect_type]['test'] == test_name:
            # Inject anomaly!
            mean += DEFECT_TO_ANOMALY_MAP[defect_type]['shift']

        # Generate random measurements for all dies for this specific test
        measurements = np.random.normal(loc=mean, scale=std, size=num_dies)
        
        for i, (y, x) in enumerate(die_coords):
            measurement = measurements[i]
            status = 'PASS' if ll <= measurement <= ul else 'FAIL'
            wafer_log_data.append([wafer_id, y, x, test_name, measurement, ll, ul, status])

    # Create a DataFrame for the wafer's log and save it as a CSV
    log_df = pd.DataFrame(wafer_log_data, columns=['waferId', 'dieY', 'dieX', 'testName', 'measurement', 'lowerLimit', 'upperLimit', 'status'])
    output_path = os.path.join(output_dir, f'{wafer_id}.csv')
    log_df.to_csv(output_path, index=False)

print("\n✅ Synthetic log generation complete.")