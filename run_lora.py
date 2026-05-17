import subprocess
import sys

python = sys.executable

files = [
    "/Users/tilak/BaseModel.py",
    "/Users/tilak/Rank.py",
    "/Users/tilak/Forwardpass.py",
    "/Users/tilak/Merge.py",
]

print("=" * 50)
print("Running LoRA Tutorial Files Sequentially")
print("=" * 50)

for file in files:
    print(f"\n>>> Running: {file.split('/')[-1]}")
    print("-" * 30)
    result = subprocess.run([python, file], capture_output=True, text=True)
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    if result.returncode != 0:
        print(f"Error in {file}")
        break

print("\n" + "=" * 50)
print("LoRA Tutorial Complete!")
print("=" * 50)
