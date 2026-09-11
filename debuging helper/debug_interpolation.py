#!/usr/bin/env python3
import argparse
import os
from glob import glob

import h5py
from tqdm import tqdm


def check_file(path):
    try:
        with h5py.File(path, "r") as f:
            keys = list(f.keys())

            has_h = "H" in keys
            has_e = "E" in keys

            return {
                "file": path,
                "keys": keys,
                "has_H": has_h,
                "has_E": has_e,
                "ok": has_h and has_e,
            }

    except Exception as e:
        return {
            "file": path,
            "keys": [],
            "has_H": False,
            "has_E": False,
            "ok": False,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--folder", type=str, required=True, help="Root folder containing .h5 files"
    )
    args = parser.parse_args()

    files = glob(os.path.join(args.folder, "**/*.h5"), recursive=True)

    print(f"Found {len(files)} .h5 files\n")

    bad = []

    for f in tqdm(files):
        result = check_file(f)

        if not result["ok"]:
            bad.append(result)

    print("\n====================")
    print("SUMMARY")
    print("====================")
    print(f"Total files: {len(files)}")
    print(f"Bad files:   {len(bad)}")

    if bad:
        print("\nBAD FILES:")
        for b in bad:
            print("\n--------------------")
            print(b["file"])
            print("keys:", b["keys"])
            if "error" in b:
                print("error:", b["error"])
            print("H:", b["has_H"], "E:", b["has_E"])

        # optional save
        out_file = "broken_h5_report.txt"
        with open(out_file, "w") as f:
            for b in bad:
                f.write(b["file"] + "\n")

        print(f"\nSaved report to {out_file}")


if __name__ == "__main__":
    main()
