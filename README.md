# IDS Project - Intrusion Detection System

An advanced **Intrusion Detection System (IDS)** built with machine learning to detect and prevent network intrusions and cyber threats in real-time.

## 🎯 Project Overview

This project implements a comprehensive intrusion detection solution leveraging machine learning models to classify network traffic as normal or malicious. The system includes data processing pipelines, advanced ML models, explainability features, and a REST API backend for easy integration.

### Key Features

- 🤖 **Machine Learning Models** - XGBoost-based classification with high accuracy
- 📊 **Data Processing** - Comprehensive data preprocessing and feature engineering
- 🔍 **Model Explainability** - SHAP-based model interpretation for transparency
- 🚀 **REST API Backend** - FastAPI-powered backend with streaming capabilities
- 💾 **SQLite Database** - Persistent storage for system data
- 🎨 **Web Frontend** - Interactive user interface for monitoring and management

## 📁 Project Structure

```
Ids_project/
├── src/                    # Source code and core logic
├── backend/                # FastAPI backend application
├── frontend/               # Web interface
├── data/                   # Data files and datasets
├── ids.db                  # SQLite database
├── requirements.txt        # Python dependencies
└── .vscode/                # VS Code configuration
```

## 🔧 Tech Stack

### Core Technologies
- **Language:** Python 3.10+
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** scikit-learn, XGBoost
- **Model Explainability:** SHAP
- **Backend Framework:** FastAPI, Uvicorn
- **Database:** SQLite
- **HTTP Client:** httpx
- **Utilities:** joblib

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Rohit-develops/Ids_project.git
   cd Ids_project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure Python 3.10+ is installed:**
   ```bash
   python --version
   ```

## 📦 Dependencies

### Key Libraries

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.24.0 | Numerical computing |
| pandas | ≥2.0.0 | Data manipulation |
| scikit-learn | ≥1.3.0 | Machine learning algorithms |
| xgboost | ≥2.0.0 | Gradient boosting classification |
| shap | ≥0.44.0 | Model explainability |
| fastapi | ≥0.110.0 | REST API framework |
| uvicorn | ≥0.29.0 | ASGI server |
| httpx | ≥0.27.0 | Async HTTP client |
| joblib | ≥1.3.0 | Model serialization |

## 🚀 Getting Started

### Running the Backend

```bash
# Start the FastAPI server
uvicorn backend.main:app --reload
```

The API will be available at `http://localhost:8000`

### Testing the API

```bash
# Example: Test SSE streaming
python -m httpx http://localhost:8000/stream
```

## 📊 Phases

The project is structured in multiple phases:

1. **Phase 1:** Data Processing & Feature Engineering
2. **Phase 2:** Model Training (XGBoost) & Explainability (SHAP)
3. **Phase 3:** Integration & Testing
4. **Phase 4:** REST API Backend Development

## 💾 Database

The project uses SQLite for persistent storage:
- **Main Database:** `ids.db`
- **WAL Files:** `ids.db-wal`, `ids.db-shm` (Write-Ahead Logging)

## 📝 Configuration

VS Code settings are configured in `.vscode/` directory for optimal development experience.

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs and issues
- Suggest improvements
- Submit pull requests

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👤 Author

**Rohit-develops** - [GitHub Profile](https://github.com/Rohit-develops)

---

**Last Updated:** April 27, 2026

For more information or support, please visit the [GitHub repository](https://github.com/Rohit-develops/Ids_project).
