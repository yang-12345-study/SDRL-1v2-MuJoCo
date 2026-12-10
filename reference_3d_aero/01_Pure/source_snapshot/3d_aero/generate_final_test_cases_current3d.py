#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Generate fixed final benchmark test cases for current 3D fair comparison"
    )
    parser.add_argument("--out-csv", type=str, default="final_test_cases_current3d.csv")
    parser.add_argument("--episodes", type=int, default=100, help="Cases per yaw angle")
    parser.add_argument(
        "--angles",
        type=str,
        default="0,10,20,30,40,50,60,70,80,90",
        help="Comma-separated yaw offset degrees",
    )
    parser.add_argument("--seed", type=int, default=20260417)

    parser.add_argument("--difficulty-min", type=float, default=2.0 / 3.0)
    parser.add_argument("--difficulty-max", type=float, default=4.0 / 3.0)
    parser.add_argument("--evader-lat-range", type=float, default=2500.0)
    parser.add_argument("--pursuer-x-min", type=float, default=2200.0)
    parser.add_argument("--pursuer-x-max", type=float, default=4200.0)
    parser.add_argument("--pursuer-center-range", type=float, default=800.0)
    parser.add_argument("--pursuer-sep-min", type=float, default=1000.0)
    parser.add_argument("--pursuer-sep-max", type=float, default=2400.0)
    args = parser.parse_args()

    angles = [int(float(x.strip())) for x in args.angles.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)

    rows = []
    case_id = 0
    for angle in angles:
        for ep in range(1, args.episodes + 1):
            e_y = float(rng.uniform(-2000.0, 2000.0))
            e_z = float(rng.uniform(500.0, 4500.0))
            p_x = float(rng.uniform(2500.0, 4500.0))
            py_c = float(rng.uniform(-800.0, 800.0))
            pz_c = float(rng.uniform(1500.0, 3500.0))
            py_sep = float(rng.uniform(800.0, 2000.0))
            pz_sep_raw = float(rng.uniform(800.0, 2000.0))
            # 防止二号追踪者直接刷在地底下 (Z必须>100)
            pz_sep = min(pz_sep_raw, pz_c - 100.0)
            
            rows.append(
                {
                    "CaseID": case_id,
                    "YawOffsetDeg": int(angle),
                    "Episode": int(ep),
                    "ResetSeed": int(rng.integers(0, 2**31 - 1)),
                    "Difficulty": float(rng.uniform(args.difficulty_min, args.difficulty_max)),
                    "Evader_Y": e_y,
                    "Evader_Z": e_z,
                    "Pursuer_X": p_x,
                    "Pursuer_YCenter": py_c,
                    "Pursuer_ZCenter": pz_c,
                    "Pursuer_YSep": py_sep,
                    "Pursuer_ZSep": pz_sep,
                }
            )
            case_id += 1

    df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"[Done] saved {len(df)} cases to {out_csv}")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
