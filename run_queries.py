import sys
import io
import os
from phases.phase4.run_query import run_query_pipeline

queries = [
    ('rnn', 'What are the applications of RNN?'),
    ('rag', 'What is Retrieval-Augmented Generation?'),
    ('promptcam', 'What is PromptCAM?')
]

os.makedirs('scratch', exist_ok=True)
with open('scratch/queries_output.txt', 'w', encoding='utf-8') as f:
    for paper, query in queries:
        f.write(f"\n--- QUERY ON {paper} ---\n")
        
        # Redirect stdout
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            run_query_pipeline(paper, query, is_json=False, reason=True)
        except Exception as e:
            print(f"Error: {e}")
        finally:
            output = sys.stdout.getvalue()
            sys.stdout = old_stdout
            f.write(output)
