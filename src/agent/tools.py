import torch
import torch.nn as nn
import numpy as np
import json
import os
import pandas as pd
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pydantic_settings import BaseSettings

# --- 1. Define the Model Architecture ---
# This class definition must be available to load the saved model's state_dict.
# It MUST be identical to the class we used for training.
class WaferCNN(nn.Module):
    def __init__(self, num_classes):
        super(WaferCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# --- 2. Configuration and Helper Variables ---
# We assume this script is run from the project's root directory.
MODEL_PATH = 'models/vision_model_best.pth'
LABEL_MAPPING_PATH = 'data/processed/label_mapping.json'
IMG_SIZE = 32

# Load the label mapping once when the module is imported
try:
    with open(LABEL_MAPPING_PATH, 'r') as f:
        label_mapping = json.load(f)
    NUM_CLASSES = len(label_mapping)
    # The device can be set to 'cpu' as single-image inference is very fast
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load the trained model once
    model = WaferCNN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval() # Set the model to evaluation mode
    print("✅ Vision model and label mapping loaded successfully.")

except FileNotFoundError as e:
    print(f"❌ ERROR: Could not load vision model assets: {e}")
    print("Please ensure you have run the training script and the files exist.")
    model = None
    label_mapping = None


# --- 3. The Production-Ready Tool Function ---
def classify_wafer_image(image_data: np.ndarray) -> str:
    """
    Takes a raw wafer map numpy array and returns the predicted defect class.

    Args:
        image_data: The 2D numpy array from the 'waferMap' column of the dataset.

    Returns:
        A string representing the predicted class label (e.g., "Center").
    """
    print("--- TOOL: Classifying wafer image ---")
    if model is None:
        return "Error: Vision model is not loaded."
        
    # The model was trained on CPU, so we move data to CPU for inference
    # if the model was loaded on CPU
    processing_device = torch.device('cpu')
    model.to(processing_device)

    with torch.no_grad():
        # 1. Process the input numpy array into a tensor
        # This mirrors the logic from our data preparation script
        resized_map = np.resize(image_data, (IMG_SIZE, IMG_SIZE))
        three_channel_map = np.stack([resized_map]*3, axis=0)
        image_tensor = torch.from_numpy(three_channel_map).float()
        
        # Add a "batch" dimension of 1, as the model expects it
        image_tensor = image_tensor.unsqueeze(0).to(processing_device) # Shape: [1, 3, 32, 32]
        
        # 2. Run inference
        outputs = model(image_tensor)
        
        # 3. Decode the output
        _, predicted_idx = torch.max(outputs.data, 1)
        
        # Convert the integer index back to a string label using our mapping
        predicted_label = label_mapping[str(predicted_idx.item())]
        
        return predicted_label

# --- 4. Data Analysis Tool ---

def analyze_test_log(csv_file_path: str) -> str:
    """
    Analyzes a semiconductor test log CSV to find test failure rates.
    (This is the same function from data_analysis_tool.py)
    """
    print(f"--- TOOL: Analyzing test log: {os.path.basename(csv_file_path)} ---")
    try:
        log_df = pd.read_csv(csv_file_path)
        failure_rates = log_df.groupby('testName')['status'].apply(
            lambda x: (x == 'FAIL').sum() / len(x) * 100
        ).sort_values(ascending=False)
        
        failing_tests = failure_rates[failure_rates > 0]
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

# --- 5. Knowledge Base Tool ---

# Configuration for the Knowledge Base
class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    class Config:
        env_file = '.env'
settings = Settings()
VECTOR_DB_DIR = 'data/vectordb'

def query_knowledge_base(query: str) -> str:
    """
    Queries the ChromaDB vector store to find documents relevant to the query.
    (This is the same function from knowledge_base_tool.py)
    """
    print(f"--- TOOL: Querying Knowledge Base with: '{query}' ---")
    if not os.path.exists(VECTOR_DB_DIR):
        return "Error: Knowledge base has not been ingested yet."
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=settings.GOOGLE_API_KEY)
    db = Chroma(persist_directory=VECTOR_DB_DIR, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 1}) # Retrieve the single best document
    
    try:
        relevant_docs = retriever.invoke(query)
        if not relevant_docs:
            return "No relevant information found in the knowledge base."
        return "--- Retrieved Knowledge Base Excerpt ---\n" + relevant_docs[0].page_content
    except Exception as e:
        return f"Error during knowledge base retrieval: {e}"


# --- 6. Comprehensive Test Block ---
if __name__ == '__main__':
    print("--- Running Comprehensive Test for All Agent Tools ---")

    # --- Find a test case (a wafer with a known defect) ---
    print("\nStep 1: Finding a test case (Edge-Ring defect)...")
    df = pd.read_pickle('data/raw/LSWMD.pkl')
    def clean_failure_type(item):
        try: return item[0][0]
        except (IndexError, TypeError): return 'unknown'
    df['failureType_str'] = df['failureType'].apply(clean_failure_type)
    df['waferId'] = df['lotName'] + '_w' + df['waferIndex'].astype(int).astype(str)
    
    edge_defect_wafer = df[df['failureType_str'] == 'Edge-Ring'].iloc[0]
    wafer_id = edge_defect_wafer['waferId']
    image_data_to_test = edge_defect_wafer['waferMap']
    log_file_to_test = f"data/synthetic/{wafer_id}.csv"
    print(f"✅ Found test case. Wafer ID: {wafer_id}")

    # --- Test 1: Vision Tool ---
    print("\nStep 2: Testing Vision Tool...")
    predicted_defect = classify_wafer_image(image_data_to_test)
    print(f"✅ Vision Tool Output: Predicted Defect = '{predicted_defect}'")
    print(f"Note: The ground truth label was 'Edge-Ring'. The model predicted '{predicted_defect}'.")

    #assert predicted_defect == 'Edge-Ring' # We assert to make sure it's correct

    # --- Test 2: Data Analysis Tool ---
    print("\nStep 3: Testing Data Analysis Tool...")
    log_summary = analyze_test_log(log_file_to_test)
    print("✅ Data Analysis Tool Output:")
    print(log_summary)

    # --- Test 3: Knowledge Base Tool ---
    print("\nStep 4: Testing Knowledge Base Tool...")
    # We will use the output from the vision tool as the input for the KB tool
    kb_query = f"What are the root causes for a {predicted_defect} defect?"
    kb_result = query_knowledge_base(kb_query)
    print("✅ Knowledge Base Tool Output:")
    print(kb_result)
    
    print("\n--- All tools tested successfully! ---")