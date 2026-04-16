
# Email Generation Assistant – AI Engineer Assessment

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![License](https://img.shields.io/badge/License-MIT-green) 
![Repo Size](https://img.shields.io/github/repo-size/Kennny7/email-generation-assistant) 
![Last Commit](https://img.shields.io/github/last-commit/Kennny7/email-generation-assistant)  
![Issues](https://img.shields.io/github/issues/yourusername/email-generation-assistant)
![Stars](https://img.shields.io/github/stars/Kennny7/email-generation-assistant)

A professional-grade prototype that generates polished, context-aware emails from structured user inputs using advanced prompt engineering strategies. This project also includes a rigorous evaluation framework to benchmark multiple LLM approaches.

</div>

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
## Why This Project Matters

This project demonstrates:

- Practical application of prompt engineering
- Comparative evaluation of LLM strategies
- Building production-style AI pipelines
- Designing domain-specific evaluation metrics

It reflects real-world AI engineering challenges rather than toy examples.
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

## Quick Demo

### Input
```json
{
  "intent": "Request deadline extension",
  "key_facts": [
    "Project delay due to unforeseen dependency",
    "New deadline requested: Friday",
    "Work is 90% complete"
  ],
  "tone": "Professional and apologetic"
}

```

### Output (Model A Example)
```
Subject: Request for Extension on Project Deadline

Dear [Manager's Name],

I hope you are doing well.

I am writing to request a short extension for the current project deadline. Due to an unforeseen dependency issue, progress was temporarily delayed. However, I am pleased to inform you that the work is now approximately 90% complete.

I would greatly appreciate it if the deadline could be extended to this Friday to ensure the final deliverable meets expected quality standards.

Thank you for your understanding.

Best regards,  
[Your Name]

```

---


## Architecture Overview

<details>
<summary>Expand</summary>

The system is designed as a modular pipeline:

1. **Input Layer**
   - Loads structured test scenarios

2. **Prompt Layer**
   - Model A: Few-shot + Chain-of-Thought
   - Model B: Role-based constrained prompting

3. **LLM Abstraction Layer**
   - Unified client (`llm_client.py`)
   - Supports OpenAI, Anthropic, Google, HuggingFace

4. **Generation Layer**
   - Produces structured email outputs

5. **Evaluation Layer**
   - Computes FIR, TAS, SFI metrics

6. **Persistence Layer**
   - JSON outputs
   - CSV evaluation reports

</details>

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
├── LICENSE.md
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
	└── test_model_availability.py
	└── test_rate_limits.py             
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

- Python 3.10+
- OpenAI API
- Anthropic Claude
- Hugging Face
- Google Gemini
- RapidFuzz
- LanguageTool
- Pandas
- python-dotenv

</div>

---

## Installation & Setup

### Prerequisites

* Python 3.10+
* pip
* At least one API key (OpenAI, Anthropic, Google, HuggingFace)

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

Open:
```bash
vim .env
```

Edit `.env`:

```
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GOOGLE_API_KEY=your_google_key_here
HUGGINGFACE_API_KEY=your_huggingface_key_here
```

5. Configure model & provider (IMPORTANT)

Open:
```bash
vim src/config.py
```
Update the model configurations:

```Python

MODEL_A_CONFIG = {
    "provider": "google",
    "model_name": "models/gemini-2.0-flash",
    "temperature": 0.3,
    "max_tokens": 1024,
}

MODEL_B_CONFIG = {
    "provider": "huggingface",
    "model_name": "Qwen/Qwen3.5-27B",
    "temperature": 0.2,
    "max_tokens": 1024,
}
```

Notes: 
- Available providers: openai | anthropic | google | huggingface
- Providers must match the model (no cross-provider models)
- Use google or huggingface if you want free usage
- You can change models anytime for experimentation

6. Verify setup

```bash
python -c "from src.config import GOOGLE_API_KEY; print('Configuration loaded')"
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
## Troubleshooting

<details>
<summary>Expand</summary>

### API Key Not Found
Ensure `.env` is properly configured.

### Rate Limits
Reduce request frequency or increase retry delay.

### Empty Outputs
Check:
- Prompt templates
- API response parsing
- Model configuration

### Evaluation Fails
Ensure generation step has been run first.

</details>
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
## Design Decisions

<details>
<summary>Expand</summary>

### Why Few-Shot + Chain-of-Thought?
- Improves reasoning and structured output
- Helps ensure inclusion of key facts

### Why Role-Playing Strategy?
- Enforces tone consistency
- Produces more natural email flow

### Why Custom Metrics Instead of BLEU/ROUGE?
- Traditional NLP metrics fail for email quality
- Needed domain-specific evaluation:
  - Fact recall
  - Tone correctness
  - Structural professionalism

### Why LLM-as-a-Judge for Tone?
- Tone is subjective and hard to quantify
- LLM evaluation provides scalable approximation

</details>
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

## Extending the Project

You can extend this system in several directions:

- Add new prompting strategies (ReAct, Self-Consistency)
- Integrate RAG for context-aware email generation
- Add user personalization memory
- Deploy as API (FastAPI / Flask)
- Build UI (Streamlit / React)
- Add feedback loop for continuous improvement
---

## License

MIT License

```
Permission is hereby granted, free of charge, to any person obtaining a copy
...

See the full license here: [LICENSE](LICENSE)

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
