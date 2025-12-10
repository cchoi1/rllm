import os
import wandb

print("=== DEBUG START ===", flush=True)
print("CWD:", os.getcwd(), flush=True)
print("WANDB_MODE:", os.getenv("WANDB_MODE"), flush=True)
print("WANDB_PROJECT:", os.getenv("WANDB_PROJECT"), flush=True)
print("WANDB_DIR:", os.getenv("WANDB_DIR"), flush=True)

# 1) Check filesystem permissions
test_dir = "/scratch/m000123/context_manager_caroline/rllm/debug_test"
os.makedirs(test_dir, exist_ok=True)
test_file = os.path.join(test_dir, "hello.txt")
with open(test_file, "w") as f:
    f.write("hello from marlowe\n")
print("Wrote", test_file, flush=True)

# 2) Minimal wandb run
run = wandb.init(
    project=os.getenv("WANDB_PROJECT", "marlowe-debug"),
    name="marlowe-debug-run",
)
wandb.log({"step": 0, "value": 1.0})
wandb.finish()
print("W&B run finished", flush=True)
print("=== DEBUG END ===", flush=True)
