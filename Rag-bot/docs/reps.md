Better chunking: overlapping chunks so sentences at boundaries are not lost

More file types: PDF and Word support using libraries like pypdf and python-docx

Show sources: print the filenames and similarity scores with each answer

Score threshold: ignore chunks below a minimum similarity score

Metadata filtering: filter by department, date or document type in Qdrant

Re-ranking: use a second model to reorder the top 10 results before sending the best 3

Web UI: wrap it in Streamlit or Gradio

Production Qdrant: run the Qdrant server in Docker or use Qdrant Cloud

Evaluation: build a small set of test questions with known answers and measure accuracy

Python: Python is a widely used, beginner‑friendly programming language known for its clear syntax, strong community support, and versatility across web development, data science, automation, AI, and more