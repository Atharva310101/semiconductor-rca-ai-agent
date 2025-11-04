# Multi-Modal AI Agent for Semiconductor Root Cause Analysis

**An end-to-end Data Science and Agentic AI project that builds an "assistant engineer" to diagnose failures in semiconductor manufacturing.**

This project demonstrates the creation of a sophisticated AI agent that can reason about complex, multi-modal data (images and text-based logs) to perform root cause analysis, a critical task in the semiconductor industry. The final application is an interactive web UI built with Streamlit.


## 📝 The Problem: The Detective's Dilemma

In a semiconductor factory (a "fab"), thousands of computer chips are built on a single silicon disc called a **wafer**. After hundreds of manufacturing steps, each chip is tested. Some inevitably fail.

This creates a critical problem for engineers: **Why did it fail?** This is called **Root Cause Analysis (RCA)**.

To solve this, an engineer acts like a detective. They look at two main pieces of evidence:
1.  **The Wafer Map (The "Crime Scene Photo"):** A visual map of the wafer showing the pattern of failing chips. Is it a cluster in the center? A ring at the edge? A scratch across the surface?
2.  **The Test Log (The "Lab Report"):** A massive data file containing thousands of precise electrical measurements for every single chip.

Manually correlating these two data sources is slow, difficult, and requires immense expertise. This project builds an AI agent to automate this detective work.

## ✨ Features

*   **Agentic Workflow:** Built with **LangGraph**, the agent intelligently decides which tool to use at each step of its analysis, mimicking a human's reasoning process.
*   **Multi-Modal Analysis:** The agent simultaneously processes **visual data** (wafer map images) and **structured data** (CSV test logs) to form a complete picture.
*   **Expert Knowledge with RAG:** The agent is equipped with a "memory" using a **Retrieval-Augmented Generation (RAG)** pipeline. It can look up expert knowledge from a custom-built vector database to understand the implications of what it finds.
*   **Custom Machine Learning:** Includes a custom-trained **PyTorch CNN model** that serves as the agent's "vision," capable of classifying complex defect patterns with high accuracy.
*   **Interactive Web UI:** A clean, professional user interface built with **Streamlit** allows a user to load a case and receive the agent's final, synthesized report.
---
## 🏗️ System Architecture

The project is built on a modular, multi-layered architecture, separating the UI, agent logic, tools, and data.

```mermaid
graph TD
    A[User via Streamlit UI] --> B{Agent Orchestrator (LangGraph)};
    
    B --> C[Tool 1: Vision Tool];
    B --> D[Tool 2: Data Analysis Tool];
    B --> E[Tool 3: Knowledge Base (RAG)];
    
    C --> F[PyTorch CNN Model (.pth)];
    D --> G[Synthetic Test Logs (.csv)];
    E --> H[Vector Database (ChromaDB)];
    
    B --> I[LLM "Brain" (Google Gemini)];
    
    I --> B;

    subgraph "Frontend"
        A
    end
    
    subgraph "Backend: Agentic Core"
        B
        I
    end
    
    subgraph "Backend: Tool Belt"
        C
        D
        E
    end
    
    subgraph "Backend: Data & Model Assets"
        F
        G
        H
    end
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **AI Agent Framework** | **LangGraph** | To build a robust, stateful, and explicit graph-based agent, representing the cutting edge in agentic AI design. |
| **LLM Engine** | **Google Gemini API** | A powerful and accessible Large Language Model that serves as the agent's central reasoning "brain." |
| **Web UI** | **Streamlit** | For its speed and ease of use in creating interactive, data-centric web applications directly from Python. |
| **Computer Vision** | **PyTorch** | A leading, industry-standard framework for training and deploying the deep learning model for image classification. |
| **RAG/Vector DB** | **ChromaDB & LangChain**| To create a fully local, persistent vector database for the agent's "memory." LangChain provides the orchestration glue. |
| **Data Science** | **Pandas, NumPy, Scikit-learn**| The foundational libraries for all data manipulation, cleaning, generation, and preparation tasks. |
| **Environment** | **Python 3.11+, venv** | A standard, isolated Python environment to ensure reproducibility and manage dependencies cleanly. |

---
## 🧠 How It Works: The Agent's Reasoning Process

The true power of this agent is its ability to synthesize conflicting information. The curated sample case (`lot5_w1`) demonstrates this perfectly.

1.  **Task Initiation:** The user loads the `lot5_w1` sample case. The ground truth label for this wafer is **'Edge-Ring'**.

2.  **Step 1: Vision Tool:** The agent first shows the wafer image to its **Vision Tool**. The PyTorch model analyzes the image and, in this case, classifies it as a **'Scratch'**. *This is the first piece of evidence, and it already conflicts with the ground truth.*

3.  **Step 2: Data Analysis Tool:** The agent then analyzes the corresponding CSV test log. The **Data Analysis Tool** finds a critical **100% failure rate for the `etch_uniformity` test**. *This is the second piece of evidence.*

4.  **Step 3: Knowledge Base Tool:** The agent, based on the vision tool's output, queries its **Knowledge Base** with "What causes a Scratch defect?". The RAG tool retrieves the `scratch_defect.md` document, which states that scratches are strongly linked to high `leakage_current_ua` failures. *This is the third piece of evidence.*

5.  **Step 4: Final Synthesis (The "Aha!" Moment):** The agent's LLM brain now reviews all the evidence:
    *   **Vision:** Says 'Scratch'.
    *   **Data:** Says `etch_uniformity` is failing 100%.
    *   **Knowledge Base:** Says a 'Scratch' should cause `leakage` failures, but the data shows none.

    The LLM reasons that a **100% failure rate in a key electrical test is a much stronger signal than a visual classification that isn't supported by the electrical data.** It correctly identifies this contradiction and concludes that the most likely root cause is a problem with the **etch process**, and the visual 'Scratch' is either a misclassification or a secondary, less important defect.

This multi-step, evidence-synthesizing process is what makes the agent intelligent and useful.

---
## 📁 Project Structure

```
multi-modal-agent/
├── data/
│   ├── raw/                # Original Kaggle dataset (LSWMD.pkl)
│   ├── processed/          # Processed tensors for model training
│   └── synthetic/          # Generated synthetic test log CSVs
├── knowledge_base/
│   ├── center_defect.md    # Expert knowledge documents for RAG
│   ├── edge_defect.md
│   └── scratch_defect.md
├── models/
│   └── vision_model_best.pth # The final, trained PyTorch model
├── notebooks/
│   ├── 01-Data-Exploration.ipynb # Initial data cleaning and EDA
│   ├── ...                   # Notebooks for data prep and model training
│   └── 05-Train-Vision-Model-Advanced.ipynb
├── reports/
│   └── figures/
│       └── training_history.png # Saved plots of model performance
├── src/
│   ├── agent/
│   │   ├── graph.py        # The core LangGraph agent definition
│   │   └── tools.py        # All three consolidated agent tools
│   └── tools/
│       ├── 01-generate_synthetic_logs.py # Script to create test logs
│       ├── ...               # Other one-off scripts
│       └── knowledge_base_tool.py # RAG ingestion and tool definition
├── .env                    # Stores the secret GOOGLE_API_KEY
├── .gitignore              # Ensures secrets and data are not committed
├── app.py                  # The main Streamlit web application script
├── README.md               # This documentation file
└── requirements.txt        # List of all Python dependencies
```
---
## 🚀 Setup and Installation

Follow these steps to set up and run the project locally.

### 1. Prerequisites
*   Python 3.11 or higher
*   Git for cloning the repository
*   An NVIDIA GPU with CUDA drivers is highly recommended for model training.

### 2. Clone the Repository
```bash
git clone <your-repository-url>
cd multi-modal-agent
```

### 3. Set Up Virtual Environment
```bash
# Create the virtual environment
python3 -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate
```

### 4. Create `requirements.txt` and Install Dependencies
First, create a `requirements.txt` file which contains all the packages needed to run the project.

```bash
pip freeze > requirements.txt
```

Now, install all the packages from the file.
```bash
pip install -r requirements.txt
```

### 5. Set Up Google Gemini API Key
1.  Create a file named `.env` in the root of the project directory.
2.  Add your API key to this file as follows:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```
3.  The `.gitignore` file is already configured to prevent this file from being committed.

### 6. Download the Dataset
1.  Ensure you have your Kaggle API key (`kaggle.json`) set up.
2.  Run the following command from the project root to download and unzip the dataset:
    ```bash
    kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw/ --unzip
    ```

---

## ▶️ Running the Project

You must run the data processing scripts in order before launching the final application.

**1. Generate Synthetic Data:**
```bash
python src/tools/01-generate_synthetic_logs.py
```

**2. Prepare Vision Data:**
Run the `notebooks/03-Prepare-Vision-Data.ipynb` notebook.

**3. Train the Vision Model (Requires GPU):**
Run the `notebooks/05-Train-Vision-Model-Advanced.ipynb` notebook.

**4. Ingest the Knowledge Base:**
```bash
python src/tools/knowledge_base_tool.py
```

**5. Launch the Streamlit Application:**
```bash
streamlit run app.py
```
A new tab should open in your browser with the running application.

## 🔮 Future Work

*   **Full User Uploads:** Implement the logic to match user-uploaded PNGs and CSVs to the raw dataset, enabling a true "bring your own data" experience.
*   **Hyperparameter Tuning:** Use a framework like Optuna to systematically search for better model hyperparameters to push the vision model's accuracy even higher.
*   **Advanced RAG:** Implement a more advanced RAG strategy, such as re-ranking retrieved documents, to provide even more relevant context to the agent.
*   **Streaming LLM Output:** Modify the Streamlit app to stream the final report token-by-token for a more responsive user experience.