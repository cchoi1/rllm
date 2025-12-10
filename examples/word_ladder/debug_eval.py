from rllm.rewards.word_ladder_reward import word_ladder_reward_fn_eval
from run_solver_flow import load_data, process_word_ladder_fn
from rllm.data.dataset import DatasetRegistry

dataset = DatasetRegistry.load_dataset("word_ladder", "test")
num_ok = 0
num_total = 0

for idx, ex in enumerate(dataset):
    task = process_word_ladder_fn(ex, idx)
    gt = ex.get("answer") or ex.get("ground_truth")

    # normalize GT into something your parser can handle
    if isinstance(gt, list):
        gt_str = " -> ".join(str(w) for w in gt)
    else:
        gt_str = str(gt)

    fake_action = f"<answer>{gt_str}</answer>"

    out = word_ladder_reward_fn_eval(task, fake_action)
    num_total += 1
    if out.reward == 1.0 and out.is_correct:
        num_ok += 1
    else:
        print("FAILED ON GT:", task["question"])
        print("  ground_truth:", gt)
        print("  reward:", out.reward, "is_correct:", out.is_correct, "meta:", out.metadata)

print("GT pass rate:", num_ok, "/", num_total, "=", num_ok / max(1, num_total))
