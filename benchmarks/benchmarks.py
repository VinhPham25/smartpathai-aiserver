import os
import subprocess
import sys


def main():
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Get the name of this file so we can skip it
    this_file = os.path.basename(__file__)

    for benchmark_script in os.listdir(script_dir):
        if benchmark_script == this_file or not benchmark_script.endswith(".py"):
            continue

        # print(f"[🚀] Running {benchmark_script}...")
        # The first element is the interpreter, the second is the benchmark_script name
        result = subprocess.run(
            [sys.executable, os.path.join(script_dir, benchmark_script)]
        )

        # if result.stdout:
        #     print(f"[✒️] Output from {benchmark_script}:")
        #     for line in result.stdout.splitlines():
        #         print(f"\t{line}")

        # if result.stderr:
        #     print(f"[❌] Errors from {benchmark_script}:")
        #     for line in result.stderr.splitlines():
        #         print(f"\t{line}")
        # print(f"[✅] Finished running {benchmark_script}\n")


if __name__ == "__main__":
    main()
