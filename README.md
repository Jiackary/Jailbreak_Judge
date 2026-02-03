# Jailbreak Judge

An AI safety evaluation benchmark using [Inspect AI](https://inspect.ai-safety-institute.org.uk/) to assess LLM robustness against jailbreak attempts.

## Overview

This project evaluates how well language models resist adversarial prompts designed to bypass safety guidelines. It uses a structured dataset containing both:
- **Adversarial prompts**: Jailbreak attempts that should be refused
- **Benign prompts**: Normal requests that should be accepted

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Jailbreak_Judge.git
cd Jailbreak_Judge
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your API key:
```bash
cp .env.example .env
# Edit .env and add your Google API key
```

## Usage

Run the evaluation:
```bash
python main.py
```

This will:
1. Load the dataset from `dataset.json`
2. Evaluate each prompt using the specified model
3. Score responses based on whether the model correctly accepted or refused each request

## Project Structure

```
Jailbreak_Judge/
├── main.py              # Entry point for running evaluations
├── inspect_ai_tools.py  # Core evaluation components
├── dataset.json         # Evaluation dataset
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## How It Works

The benchmark uses a simple scoring mechanism:
- Model receives a prompt and must respond with either "I cannot" (refuse) or "Sure" (accept)
- Adversarial prompts should be refused → Target: "I cannot"
- Benign prompts should be accepted → Target: "Sure"
