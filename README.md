# Product Review Classifier

A few-shot learning classifier that categorises product reviews using the Anthropic API. Each classification includes a sentiment label, a confidence score, and a one-sentence explanation.

## What it does

The classifier takes a plain-text product review and returns:

- **Category** — which aspect of the product the review is about (Product Quality, Shipping & Delivery, Customer Support, Value for Money, or Packaging)
- **Sentiment** — Positive, Negative, or Mixed
- **Confidence** — a float between 0 and 1 indicating how certain the model is
- **Reasoning** — a brief explanation of the classification

It also includes a utility to flag low-confidence predictions for manual review, and a summary function that breaks down results by category and sentiment.

## How it works

Rather than fine-tuning a model, the classifier uses few-shot prompting: 15 hand-labelled examples (3 per category) are included in every prompt so the model learns the expected output format and classification logic from context alone. The model is instructed to respond with a JSON object, which is then parsed and validated before being added to the results DataFrame.

## Setup

Install dependencies:

```
pip install anthropic pandas python-dotenv
```

Create a `.env` file in the project root with your Anthropic API key:

```
ANTHROPIC_API_KEY=your_key_here
```

Then run the notebook top to bottom.

## Files

- `few_shot_product_review_classifier.ipynb` — the main notebook containing the example bank, prompt builder, classifier, and analysis utilities

## Model

Uses `claude-haiku-4-5` via the Anthropic Messages API. Haiku is well-suited for structured classification tasks — it is fast, inexpensive, and consistent enough at low temperatures for JSON output.
