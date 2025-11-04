import pandas as pd
import os

def analyze_test_log(csv_file_path: str) -> str:
    """
    Analyzes a semiconductor test log CSV to find test failure rates.

    This function takes the file path of a synthetic test log, calculates the
    failure rate for each unique test name, and returns a formatted string
    summarizing the findings. This output is designed to be easily parsable

    Args:
        csv_file_path: The full path to the CSV log file.

    Returns:
        A string summarizing the test results, highlighting the highest
        failure rates. Returns an error message if the file cannot be processed.
    """
    print(f"--- TOOL: Analyzing test log: {csv_file_path} ---")
    try:
        # 1. Load the data using pandas
        log_df = pd.read_csv(csv_file_path)

        # 2. Calculate failure rates
        # Group by the test name, then for each group, calculate the percentage of 'FAIL' statuses
        failure_rates = log_df.groupby('testName')['status'].apply(
            lambda x: (x == 'FAIL').sum() / len(x) * 100
        )
        
        # 3. Sort the results to show the worst offenders first
        failure_rates = failure_rates.sort_values(ascending=False)
        
        # 4. Filter for only the tests that actually have failures
        failing_tests = failure_rates[failure_rates > 0]

        # 5. Format the output string for the LLM
        if failing_tests.empty:
            return "No failing tests found in the log."
        
        summary_lines = ["Log Analysis Complete. High failure rates detected:", "---"]
        for test_name, rate in failing_tests.items():
            summary_lines.append(f"- Test '{test_name}': {rate:.2f}% failure rate.")
        
        return "\n".join(summary_lines)

    except FileNotFoundError:
        return f"Error: The file '{csv_file_path}' was not found."
    except Exception as e:
        return f"An unexpected error occurred during log analysis: {e}"


# --- Testing Block ---
# This code will only run when you execute this script directly (e.g., "python data_analysis_tool.py")
# It allows us to test the tool in isolation.
if __name__ == '__main__':
    print("--- Running Test for DataAnalysisTool ---")
    
    # We will re-use the verification logic from our notebook to find a known bad file
    # First, find the waferId of a wafer with a 'Center' defect
    try:
        df = pd.read_pickle('data/raw/LSWMD.pkl')
        def clean_failure_type(item):
            try: return item[0][0]
            except (IndexError, TypeError): return 'unknown'
        df['failureType_str'] = df['failureType'].apply(clean_failure_type)
        df['waferId'] = df['lotName'] + '_w' + df['waferIndex'].astype(int).astype(str)
        
        center_defect_wafer = df[df['failureType_str'] == 'Center'].iloc[0]
        test_wafer_id = center_defect_wafer['waferId']
        
        # Construct the path to its corresponding synthetic log
        test_file = f"data/synthetic/{test_wafer_id}.csv"
        
        print(f"\nTesting with a known 'Center' defect log: {test_file}")

        # Call our main function to analyze the log
        analysis_result = analyze_test_log(test_file)

        print("\n--- Tool Output ---")
        print(analysis_result)
        print("--------------------")

    except Exception as e:
        print(f"\nAn error occurred during the test setup: {e}")
        print("Please ensure you have run the data generation scripts first.")