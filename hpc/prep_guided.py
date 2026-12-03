from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAMBDAS = ["0.0", "1.0", "2.0", "3.0", "5.0", "10.0"]
TARGET_FAMILY = 0          # AcyP, the only family generated so far
N_PER_SETTING = 200

for tag in ["CG", "CGF"]:
    frames = []
    for lam in LAMBDAS:
        path = ROOT / f"results/sequences/generated_{tag}_200_{lam}_{TARGET_FAMILY}.csv"
        if not path.exists():
            print(f"  skipping {path.name}: not there")
            continue
        frame = pd.read_csv(path, skip_blank_lines=False)
        # The CFG files on this branch are cumulative: each one repeats every weaker
        # setting before its own 200. The last N rows are the ones for this lambda.
        if len(frame) > N_PER_SETTING:
            print(f"  {path.name}: {len(frame)} rows, taking the last {N_PER_SETTING}")
            frame = frame.tail(N_PER_SETTING)
        frame = frame.reset_index(drop=True)
        frame["setting"] = f"{tag}_lambda{lam}"
        frame["id"] = [f"{tag}_l{lam}_{i}" for i in range(len(frame))]
        frames.append(frame[["id", "sequence", "setting"]])

    if not frames:
        continue
    combined = pd.concat(frames, ignore_index=True)
    out = ROOT / f"results/sequences/guided_{tag}.csv"
    combined.to_csv(out, index=False)
    print(f"{out.relative_to(ROOT)}: {len(combined)} rows, "
          f"{combined['setting'].nunique()} settings")