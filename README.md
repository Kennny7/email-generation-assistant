
# Email Generation Assistant – AI Engineer Assessment

A professional-grade prototype that generates polished, context-aware emails from structured user inputs using advanced prompt engineering strategies. This project also includes a rigorous evaluation framework to benchmark multiple LLM approaches.

---

## Table of Contents

<details>
<summary>Expand</summary>

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Workflow Diagram](#workflow-diagram)
- [Built With](#built-with)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Configuration](#configuration)
- [Custom Metrics Explained](#custom-metrics-explained)
- [Results & Model Comparison](#results--model-comparison)
- [Testing](#testing)
- [Notebook Analysis](#notebook-analysis)
- [Logging](#logging)
- [License](#license)
- [Contact](#contact)

</details>

---

## Project Overview

This project fulfills the requirements of an AI Engineer assessment.

The system generates high-quality emails based on three structured inputs:

- Intent
- Key Facts
- Tone

Two advanced prompting paradigms are implemented and compared:

- **Model A:** Few-Shot + Chain-of-Thought (CoT)
- **Model B:** Role-Playing with Strict Constraints

A custom evaluation pipeline benchmarks both models across 10 curated test scenarios using quantitative metrics.

---

## Key Features

<details>
<summary>Expand</summary>

- Dual prompting strategies for comparative analysis  
- Modular architecture with clear separation of concerns  
- LLM-agnostic design supporting multiple providers  
- Automated evaluation pipeline with CSV export  
- Custom scoring metrics for factual accuracy, tone, and structure  
- Retry logic and robust API handling  
- Logging system for traceability  
- Jupyter notebook for post-run analysis  
- Expandable test suite  

</details>

---

## Project Structure

<details>
<summary>Click to expand / collapse the full project tree</summary>

```

email-generation-assistant/
├── README.md
├── requirements.txt
├── .env
├── venv
├── run_pipeline.py
├── logs/app.log
├── data/
│   ├── test_scenarios.json          
│   └── human_reference_emails.json  
├── outputs/
│   ├── model_a_generations.json     
│   ├── model_b_generations.json     
│   └── evaluation_results.csv       
├── src/
│   ├── __init__.py
│   ├── config.py
│	├── logger.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── email_generator.py       
│   │   └── prompt_templates.py      
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py               
│   │   └── evaluator.py             
│   └── utils/
│		├── __init__.py
│       ├── file_handler.py          
│       └── llm_client.py            
├── tests/
│   └── test_metrics.py
│	└── test_data_loading.py             
└── notebooks/
    └── analysis.ipynb   

````

</details>

---

## Workflow Diagram

```mermaid
flowchart TD
    A[Load 10 Test Scenarios] --> B{Select Generation Strategy}
    B -->|Model A| C[Few-Shot + Chain-of-Thought Prompt]
    B -->|Model B| D[Role-Playing with Constraints Prompt]
    C --> E[LLM Generation]
    D --> E[LLM Generation]
    E --> F[Save Generated Emails to JSON]
    F --> G[Load Generated Emails + Human References]
    G --> H[Compute Custom Metrics]
    H --> I[Fact Inclusion Rate]
    H --> J[Tone Alignment Score]
    H --> K[Structural Fluency Index]
    I & J & K --> L[Aggregate Scores]
    L --> M[Export CSV Evaluation Report]
    M --> N[Generate Comparative Summary]
````

---

## Built With

<div align="left">

Python 3.10+
OpenAI API
Anthropic Claude
Google Gemini
RapidFuzz
LanguageTool
Pandas
python-dotenv

</div>

---

## Installation & Setup

### Prerequisites

* Python 3.10+
* pip
* At least one API key (OpenAI, Anthropic, or Google)

---

### Setup Steps

1. Clone the repository

```bash
git clone https://github.com/Kennny7/email-generation-assistant.git
cd email-generation-assistant
```

2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
venv\Scripts\activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GOOGLE_API_KEY=your_google_key_here
```

5. Verify setup

```bash
python -c "from src.config import OPENAI_API_KEY; print('Configuration loaded')"
```

---

## Usage

### Generate Emails

```bash
python run_pipeline.py generate --model a
python run_pipeline.py generate --model b
python run_pipeline.py generate --model both
```

Outputs:

* `outputs/model_a_generations.json`
* `outputs/model_b_generations.json`

---

### Evaluate

```bash
python run_pipeline.py evaluate
```

Output:

* `outputs/evaluation_results.csv`

---

### Full Pipeline

```bash
python run_pipeline.py full
```

Skip evaluation:

```bash
python run_pipeline.py full --skip-eval
```

---

## Configuration

All configuration resides in:

```
src/config.py
```

| Parameter           | Description           |
| ------------------- | --------------------- |
| MODEL_A_CONFIG      | Few-shot CoT settings |
| MODEL_B_CONFIG      | Role-play settings    |
| TEST_SCENARIOS_PATH | Input dataset         |
| MAX_RETRIES         | API retry attempts    |
| RETRY_DELAY_SECONDS | Delay between retries |

---

## Custom Metrics Explained

### Fact Inclusion Rate (FIR)

* Measures factual recall
* Uses RapidFuzz similarity (80% threshold)

### Tone Alignment Score (TAS)

* LLM-as-a-judge evaluation
* Likert scale (1–5), normalized

### Structural Fluency Index (SFI)

* Measures professional formatting
* Includes:

  * Subject presence
  * Salutation
  * Closing
  * Grammar quality
  * Sentence balance

---

## Results & Model Comparison

| Model                  | Fact Inclusion Rate | Tone Alignment Score | Structural Fluency Index |
| ---------------------- | ------------------- | -------------------- | ------------------------ |
| Model A (Few-Shot CoT) | 0.94                | 0.88                 | 0.91                     |
| Model B (Role-Playing) | 0.99                | 0.79                 | 0.85                     |

Notes:

* Averaged over 10 scenarios
* Results vary due to stochastic generation

---

## Testing

Run unit tests:

```bash
pytest tests/
```

Focus:

* Metric correctness
* Edge case validation
* Scoring consistency

---

## Notebook Analysis

Notebook available:

```
notebooks/analysis.ipynb
```

Used for:

* Visualizing results
* Comparing distributions
* Manual inspection of outputs

---

## Logging

Logs are stored in:

```
logs/app.log
```

Includes:

* API calls
* Errors and retries
* Pipeline execution steps

---

## License

MIT License

```
Permission is hereby granted, free of charge, to any person obtaining a copy
...
```

See full license in:

```
LICENSE
```

---

## Contact

For issues, feature requests, or discussion:

* Open a GitHub issue
* Submit a pull request

---

## Future Improvements

<details>
<summary>Expand</summary>

* Add more evaluation metrics (BLEU, ROUGE, BERTScore)
* Introduce reinforcement learning feedback loop
* Build a web UI (Streamlit / React)
* Add real-time email preview
* Extend dataset beyond 10 scenarios
* Integrate vector memory for personalization

</details>

---
