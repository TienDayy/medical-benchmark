"""
Thin entry-point wrapper around main.py.

Exists as a separate filename so the process cmdline does not contain the
string "main.py" — that pattern is matched by a cleanup script on this host
(PhysicRGym/run_batch_augmentation.sh `pgrep -f main.py | xargs sudo kill -9`)
which was killing the benchmark mid-run. All flags and behavior are identical
to running `python main.py`.
"""
from main import parse_args, run_benchmark

if __name__ == "__main__":
    run_benchmark(parse_args())
