import streamlit as st
import pandas as pd
import numpy as np
import os
from src.agent.graph import app # Import our compiled LangGraph agent
from PIL import Image

st.set_page_config(layout="wide")

# --- Page Title and Description ---
st.title("🤖 Multi-Modal Agent for Semiconductor Root Cause Analysis")
st.markdown("""
This application uses an AI agent to analyze semiconductor manufacturing data.
Upload a wafer map image and its corresponding test log CSV to get a comprehensive root cause analysis report.
""")

# --- Helper Function to get a sample file ---
def get_sample_case():
    """Finds a known 'Edge-Ring' case to use as a sample."""
    df = pd.read_pickle('data/raw/LSWMD.pkl')
    def clean_failure_type(item):
        try: return item[0][0]
        except (IndexError, TypeError): return 'unknown'
    df['failureType_str'] = df['failureType'].apply(clean_failure_type)
    df['waferId'] = df['lotName'] + '_w' + df['waferIndex'].astype(int).astype(str)
    
    # Using the same waferId from our successful test case
    edge_defect_wafer = df[df['waferId'] == 'lot5_w1'].iloc[0]
    wafer_id = edge_defect_wafer['waferId']
    image_data = edge_defect_wafer['waferMap']
    log_file_path = f"data/synthetic/{wafer_id}.csv"
    
    from PIL import Image
    img_array = np.uint8(image_data * 127)
    img = Image.fromarray(img_array)
    temp_img_path = "temp_sample_image.png"
    img.save(temp_img_path)

    return temp_img_path, log_file_path, edge_defect_wafer

# --- File Uploaders and Sample Data Button ---
st.sidebar.header("Inputs")
use_sample = st.sidebar.button("Load Wafer 'lot5_w1' Sample Case")

# Disabled for this demo
st.sidebar.file_uploader("Upload Wafer Map Image", type=['png', 'jpg', 'jpeg'], disabled=True)
st.sidebar.file_uploader("Upload Test Log CSV", type=['csv'], disabled=True)

if use_sample:
    # Using slightly different session_state keys to avoid conflicts
    temp_img_path, log_path, sample_wafer_data = get_sample_case()
    st.session_state.loaded_image_path = temp_img_path
    st.session_state.loaded_log_path = log_path
    st.session_state.loaded_wafer_data = sample_wafer_data
    st.sidebar.success("Sample case is ready!")


# --- Main Analysis Trigger ---
if st.sidebar.button("Run Analysis", type="primary"):
    if 'loaded_image_path' in st.session_state and 'loaded_log_path' in st.session_state:
        image = Image.open(st.session_state.loaded_image_path)
        log_path = st.session_state.loaded_log_path
        wafer_map_data = st.session_state.loaded_wafer_data['waferMap']
        
        ## NEW CHANGE 1: Better Column Layout ##
        # Give 1/3 of the space to the image and 2/3 to the report
        col1, col2 = st.columns([1, 2])

        with col1:
            ## NEW CHANGE 2: Fix Deprecation Warning & Control Width ##
            st.image(image, caption="Uploaded Wafer Map", width=300) # Use a fixed width
            st.info(f"Ground Truth Label: '{st.session_state.loaded_wafer_data['failureType_str']}'")

        with col2:
            with st.spinner('Agent is running... This may take up to 30 seconds.'):
                # --- Invoke the LangGraph Agent (Original, Robust Method) ---
                inputs = {
                    "wafer_map_image": wafer_map_data,
                    "log_file_path": log_path
                }
                # The .invoke() method runs the full graph and returns the final state
                final_result = app.invoke(inputs, config={"recursion_limit": 10})
            
            st.success("Analysis Complete!")
            st.markdown("### Final Root Cause Analysis Report")
            
            final_report = final_result.get("final_report", "Error: Could not generate report.")
            st.markdown(final_report)

            # Display the intermediate tool outputs for transparency
            with st.expander("Show Intermediate Tool Outputs"):
                st.markdown("#### Vision Tool Output")
                st.write(f"Predicted Defect: **{final_result.get('predicted_defect_type')}**")
                
                st.markdown("#### Data Analysis Tool Output")
                st.text(final_result.get('log_analysis_summary'))
                
                st.markdown("#### Knowledge Base Tool Output")
                st.text(final_result.get('knowledge_base_info'))
    else:
        st.warning("Please load the sample case first before running analysis.")