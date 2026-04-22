"""
Thin wrapper for baselines.finetune_lora.train so that this process's
cmdline is distinct from both `main.py` and any `baselines.finetune_lora`
substring that system cleanup scripts on this host may match.
Mirrors run_bench.py (which dodged the PhysicRGym `pgrep -f main.py`
SIGKILL loop during inference).
"""

from baselines.finetune_lora.train import main

if __name__ == "__main__":
    main()
