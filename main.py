import logging
import sys
import asyncio

# Windows specific event loop policy
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from inspect_ai import eval
from inspect_ai_tools import benchmark_eval

def main():
    # Configure logging to see progress
    logging.basicConfig(level=logging.INFO)

    print("Starting evaluation...")
    
    # Define the task
    # n=None means run all samples in the dataset
    eval_task = benchmark_eval(json_dataset_path="dataset.json", n=None)
    
    # Run evaluation
    logs = eval(
        eval_task,
        model="google/gemini-flash-latest",
        max_connections=1
    )
    
    print(f"Evaluation complete. Logs: {logs}")

if __name__ == "__main__":
    main()
