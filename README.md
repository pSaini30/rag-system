# RAG System

This project implements a Retrieval-Augmented Generation (RAG) system for machine learning applications.

## Project Structure
- `app.py`: Main application script.
- `requirement.txt`: Python dependencies.
- `data/docs/`: Directory for document data.
- `vectorstore/index.faiss`: FAISS vector index for document retrieval.


## Setup
1. (Recommended) Create and activate a virtual environment:
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirement.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```

## Notes
- The `/data` and `/vectorstore` directories are ignored by git (see `.gitignore`).
- Make sure to populate `data/docs/` with your source documents before running the application.
