import random

from datasets import Dataset
import reasoning_gym

from rllm.data.dataset import DatasetRegistry


def prepare_arc_agi_1_data(
    total_size: int = 20000,
    test_size: int = 1024,
    seed: int = 42,
):
    """
    Prepare the ARC-AGI-1 task dataset from Reasoning Gym.

    We:
      - Generate `total_size` ARC-AGI-1 entries with Reasoning Gym.
      - Use the first `test_size` examples as test, the rest as train.
      - Register train/test splits with DatasetRegistry under 'arc-agi-1'.

    Each row has:
      question: str
      answer: str              (solution from RG)
      ground_truth: str        (same as answer, for consistency)
      metadata: dict           (Reasoning Gym metadata, including source_dataset)
      data_source: "arc-agi-1"
    """
    random.seed(seed)

    # --- Generate data from Reasoning Gym ---
    rg_dataset = reasoning_gym.create_dataset(
        "arc_agi",
        size=total_size,
        seed=seed,
    )

    # Convert RG entries to a HuggingFace Dataset-compatible list of dicts.
    rows = []
    for entry in rg_dataset:
        # Expected keys: "question", "answer", "metadata"
        question = entry["question"]
        answer = entry["answer"]
        metadata = dict(entry.get("metadata", {}))

        # Ensure we have a source_dataset tag for scoring if needed
        metadata.setdefault("source_dataset", "arc-agi-1")

        rows.append(
            {
                "question": question,
                "answer": answer,
                "ground_truth": answer,
                "metadata": metadata,
                "data_source": "arc-agi-1",
            }
        )

    hf_dataset = Dataset.from_list(rows)
    total_size = len(hf_dataset)

    if test_size >= total_size:
        raise ValueError(
            f"test_size ({test_size}) must be smaller than total_size ({total_size})"
        )

    # --- Train / test split ---
    test_dataset = hf_dataset.select(range(test_size))
    train_dataset = hf_dataset.select(range(test_size, total_size))

    # --- Register datasets with DatasetRegistry ---
    train_dataset = DatasetRegistry.register_dataset(
        "arc-agi-1", train_dataset, "train"
    )
    test_dataset = DatasetRegistry.register_dataset(
        "arc-agi-1", test_dataset, "test"
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    return train_dataset, test_dataset


if __name__ == "__main__":
    train_dataset, test_dataset = prepare_arc_agi_1_data()

    print("Train dataset path:", train_dataset.get_data_path())
    print("Test dataset path:", test_dataset.get_data_path())

    # Print a couple samples
    print("\nSample train example:")
    print(train_dataset[0])
    print("\nSample test example:")
    print(test_dataset[0])
