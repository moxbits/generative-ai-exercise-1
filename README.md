# Identifying Scientific Conflicts Between Research Papers Using LLMs

A small research project exploring how Large Language Models (LLMs) can identify and classify scientific disagreements between research papers using different prompting strategies.

## Overview

Scientific papers sometimes report conflicting findings, challenge previous conclusions, or fail to reproduce earlier experiments. Identifying these disagreements requires comparing research claims, methodologies, and experimental results.

This project investigates whether an LLM can automatically identify such conflicts and classify them into predefined categories.

The experiments use the **Groq API** and the `qwen/qwen3.8-27b` model to analyze three pairs of research papers.

## Objectives

- Identify the main conflicting claim between two research papers.
- Classify each conflict into an established category.
- Generate a short explanation supported by the papers.
- Compare the performance of two prompting strategies.
- Evaluate the accuracy and quality of the generated results against manually prepared gold labels.

## Conflict Categories

The model classifies disagreements into one of six categories:

| Category | Description |
|---|---|
| Contradictory results | Studies report opposing findings about the same question. |
| Methodological disagreement | Different methods or experimental setups lead to different conclusions. |
| Replication failure | A later study cannot reproduce an earlier finding. |
| Definition / scope mismatch | Apparent disagreement results from different definitions, populations, or conditions. |
| Effect-size disagreement | Studies find effects in the same direction but estimate substantially different magnitudes. |
| Outdated information | More recent evidence challenges an earlier claim. |

## Prompting Strategies

Two prompting strategies are implemented and evaluated.

### 1. Zero-shot Prompting

The model receives the two papers and is directly asked to identify the conflicting claim, classify the conflict, and explain its reasoning.

### 2. Structured Prompting

The model receives a more structured set of instructions, including a worked example. It is guided to compare the papers systematically before producing its classification.

Both strategies use the same paper content, conflict categories, and JSON output schema to ensure a fair comparison.

## Paper Pairs

The project evaluates three research paper pairs:

| Pair | Research Area | Main Topic | Gold Conflict Type |
|---|---|---|---|
| 1 | Computer Science | Neural Collaborative Filtering vs. Matrix Factorization | Replication failure |
| 2 | Psychology | Power Posing and Its Psychological Effects | Replication failure |
| 3 | Psychology | Prosocial Video Games and Helping Behavior | Replication failure |

Bibliographic details and source links are included in the project data.

## Project Structure

```text
.
├── main.py              # Main experiment and Groq API calls
├── papers-data.json          # Paper pairs and conflict category definitions
├── results.json         # Generated LLM results
├── gold-pair1.json      # Gold-standard labels for paper pair 1
├── gold-pair2.json      # Gold-standard labels for paper pair 2
├── gold-pair3.json      # Gold-standard labels for paper pair 3
├── PDFs/                # Research paper pairs
├── Report.odt           # Project report (editable OpenDocument format)
├── Report.pdf           # Project report (PDF format)
├── requirements.txt     # Python dependencies
├── .env                 # API configuration (not committed)
├── .gitignore
└── README.md
```


## Requirements

- Python 3.9+
- A Groq API key
- Internet connection

Python dependencies:

```bash
pip install groq python-dotenv
```

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/moxbits/generative-ai-exercise-1.git
cd generative-ai-exercise-1
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

If a `requirements.txt` file is not included, install the dependencies manually:

```bash
pip install groq python-dotenv
```

**3. Configure your API key**

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b
```

Replace `your_groq_api_key` with your actual Groq API key.

**Important:** Never commit your `.env` file or expose your API key publicly.

**4. Run the experiment**

```bash
python main.py
```

The script processes all three paper pairs using both prompting strategies and saves the generated results to `results.json`.

## Output Format

Each model response follows a structured JSON format:

```json
{
  "conflicting_claim": "Description of the disagreement between the papers.",
  "conflict_type": "Replication failure",
  "explanation": "A concise explanation of how the findings differ."
}
```

The model is instructed to return one of the six predefined conflict categories.

## Evaluation

The generated results are evaluated against manually prepared gold labels using three criteria:

1. **Conflict classification:** Whether the predicted category matches the gold label.
2. **Claim accuracy:** Whether the model correctly identifies the central disagreement.
3. **Explanation quality:** Manual assessment on a scale from 1 to 5.

### Experimental Results

| Prompting Strategy | Correct Classifications | Average Explanation Score |
|---|---:|---:|
| Zero-shot | 3/3 | 4.0/5 |
| Structured | 2/3 | 3.3/5 |

In this small experiment, zero-shot prompting performed slightly better. However, the limited number of paper pairs means that these results should not be generalized.

## Limitations

- Only three paper pairs are evaluated.
- Some disagreements require full-text evidence rather than abstracts alone.
- The model may overlook important methodological differences or misinterpret the scope of a claim.
- Explanation quality involves subjective human evaluation.
- LLM outputs can be incomplete or truncated.

Retrieval-Augmented Generation (RAG) could improve future versions by retrieving relevant sections, tables, and experimental results from the original papers.

## Future Improvements

- Evaluate more paper pairs across different research domains.
- Compare additional LLMs and prompting techniques.
- Introduce automated evaluation against gold labels.
- Integrate RAG to retrieve relevant evidence from full research papers.
- Improve JSON validation and handling of incomplete model responses.

## Author

**Mohammad Elahi**

## License

This project was developed for educational and research purposes.
