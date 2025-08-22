# DGA Detector with AutoML, XAI, and Generative AI

This project implements a complete DGA (Domain Generation Algorithm) detection pipeline using:
- **AutoML**: scikit-learn Random Forest for model training
- **XAI**: SHAP explanations for model interpretability
- **Generative AI**: Google Gemini for incident response playbook generation

## Files

- `1_train_simple.py`: Trains the DGA detection model
- `2_analyze_simple.py`: Analyzes domains with prediction, SHAP, and playbook generation
- `data_utils.py`: Feature extraction utilities
- `playbook_gen.py`: Deterministic playbook generation
- `requirements.txt`: Python dependencies

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model:
```bash
python 1_train_simple.py
```

3. Analyze a domain:
```bash
python 2_analyze_simple.py --domain google.com
```

## Optional: Google API Key

For GenAI playbook generation, set your API key:
```bash
export GOOGLE_API_KEY="your_api_key_here"
```

## Output

The analysis provides:
- Domain classification (DGA vs Legitimate)
- SHAP feature importance scores
- Deterministic incident response playbook
- AI-generated prescriptive playbook (if API key is set)