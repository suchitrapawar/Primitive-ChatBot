# GK & Technical QA App

A simple, fast question-answering web app built with **Gradio** that answers general knowledge and basic computer science / programming questions.

- First tries to find an exact match in a curated database of ~50 high-quality Q&A pairs  
- Falls back to **Google Flan-T5-small** (lightweight T5 model) when no exact match is found

Perfect for quick demos, educational tools, or as a starting point for more advanced RAG / domain-specific QA applications.

## Features

- Very fast responses for common questions (exact database lookup)
- AI fallback for questions not in the database
- Case-insensitive & punctuation-insensitive matching
- Clean, minimal Gradio interface
- Lightweight model (~300 MB) → runs well even on modest hardware

## Example Questions That Get Exact Answers

- Who is known as the father of the computer?
- What is the capital of India?
- Difference between RAM and ROM
- What is polymorphism in OOP?
- Difference between list and tuple in Python
- What is the longest river in the world?
-and some question

## Installation

```bash
# Recommended: create a virtual environment first
python -m venv venv
source venv/bin/activate    # Linux / macOS
# venv\Scripts\activate     # Windows

pip install --upgrade pip
pip install gradio transformers torch
