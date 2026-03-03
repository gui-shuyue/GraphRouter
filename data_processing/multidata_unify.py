import pandas as pd
from utils import loadjson, get_embedding, savepkl, loadpkl
import yaml

def generate_unified_qa_dataset(output_path='data/unified_qa_data.csv', sample_size=500):
    """
    Generate a unified question-answering dataset from HotpotQA only.

    Parameters:
    sample_size (int): Number of samples to extract from HotpotQA (default 500: 450 train + 50 test)
    output_path (str): Path to save the output CSV file

    Returns:
    pandas.DataFrame: The generated unified dataset
    """
    # Initialize result DataFrame
    df = pd.DataFrame(columns=[
        'task_id', 'query', 'ground_truth', 'metric',
        'task_description'
    ])

    hotpotqa_description = (
        'The HotpotQA dataset is designed for multi-hop question-answering tasks, '
        'requiring the model to reason across multiple pieces of evidence to arrive at '
        'a correct answer. It emphasizes complex reasoning, information retrieval from '
        'disparate sources, and the ability to handle hard questions that demand '
        'multi-step inference.'
    )

    # Load HotpotQA data — top-level key is "test"
    raw = loadjson('data/HotpotQA/HotpotQA.json')
    samples = raw['test'][:sample_size]

    for item in samples:
        new_row = {
            'task_id': 'HotpotQA',
            'query': item['problem'],
            'ground_truth': item['answer'],
            'metric': 'f1_score',
            'task_description': hotpotqa_description
        }
        df = df._append(new_row, ignore_index=True)

    print(f"[multidata_unify] Loaded {len(df)} HotpotQA samples.")

    # Save results to CSV
    df.to_csv(output_path, index=False)

    return df


# Usage example
if __name__ == "__main__":
    # Open config file
    with open("configs/config.yaml", 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    # Generate dataset with default sample size
    unified_dataset = generate_unified_qa_dataset(config['unified_qa_data_path'])

    # Or specify custom sample size
    # unified_dataset = generate_unified_qa_dataset(config['unified_qa_data_path'],sample_size=100)