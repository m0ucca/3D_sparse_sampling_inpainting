import os
import re
import h5py
from collections import defaultdict

# =========================================================
# CONFIG
# =========================================================

TRAIN_DIR = "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train"

FULL_DIR = os.path.join(TRAIN_DIR, "full")
SPARSE_DIR = os.path.join(TRAIN_DIR, "sparse")

# =========================================================
# REGEX
# =========================================================

pattern_full = re.compile(r"(.+)_subvol_(\d+)\.h5$")
pattern_sparse = re.compile(r"(.+)_subvol_(\d+)_sparse\d+\.h5$")

# =========================================================
# HELPERS
# =========================================================

def collect_files(folder, sparse=False):

    patients = defaultdict(list)

    for fname in os.listdir(folder):

        if not fname.endswith(".h5"):
            continue

        match = (
            pattern_sparse.match(fname)
            if sparse
            else pattern_full.match(fname)
        )

        if match is None:
            continue

        patient = match.group(1)
        subvol_id = int(match.group(2))

        full_path = os.path.join(folder, fname)

        patients[patient].append((subvol_id, full_path))

    return patients


def summarize_patient(entries):

    entries = sorted(entries, key=lambda x: x[0])

    last_id, last_file = entries[-1]

    try:
        with h5py.File(last_file, "r") as f:

            z_start = int(f.attrs.get("z_start", -1))
            z_end = int(f.attrs.get("z_end", -1))

    except Exception as e:

        z_start = -1
        z_end = -1

    return {
        "count": len(entries),
        "last_id": last_id,
        "z_start": z_start,
        "z_end": z_end,
    }


# =========================================================
# MAIN
# =========================================================

full_patients = collect_files(FULL_DIR, sparse=False)
sparse_patients = collect_files(SPARSE_DIR, sparse=True)

all_patients = sorted(
    set(full_patients.keys()) | set(sparse_patients.keys())
)

# =========================================================
# CHECKS
# =========================================================

problems = []

print("=" * 90)
print("PATIENT CHECK")
print("=" * 90)

for patient in all_patients:

    print(f"\nPATIENT: {patient}")
    print("-" * 90)

    full_exists = patient in full_patients
    sparse_exists = patient in sparse_patients

    # -----------------------------------------------------
    # Missing full/sparse
    # -----------------------------------------------------

    if not full_exists:

        print("[ERROR] FULL missing")
        problems.append((patient, "FULL missing"))
        continue

    if not sparse_exists:

        print("[ERROR] SPARSE missing")
        problems.append((patient, "SPARSE missing"))
        continue

    # -----------------------------------------------------
    # Summaries
    # -----------------------------------------------------

    full_info = summarize_patient(full_patients[patient])
    sparse_info = summarize_patient(sparse_patients[patient])

    print(
        f"FULL   : n={full_info['count']} "
        f"last={full_info['last_id']} "
        f"z={full_info['z_start']}->{full_info['z_end']}"
    )

    print(
        f"SPARSE : n={sparse_info['count']} "
        f"last={sparse_info['last_id']} "
        f"z={sparse_info['z_start']}->{sparse_info['z_end']}"
    )

    # -----------------------------------------------------
    # Check count mismatch
    # -----------------------------------------------------

    if full_info["count"] != sparse_info["count"]:

        msg = (
            f"Mismatch FULL={full_info['count']} "
            f"SPARSE={sparse_info['count']}"
        )

        print(f"[PROBLEM] {msg}")

        problems.append((patient, msg))

    # -----------------------------------------------------
    # Check z_end divisibility by 10
    # -----------------------------------------------------
    if full_info["z_end"] % 8 == 0 and full_info["z_end"] % 10 == 0 :

        msg = (
            f"FULL last z_end={full_info['z_end']} "
            f"(divisible by 10)"
        )

        print(f"[PROBLEM] {msg}")

        problems.append((patient, msg))
    if sparse_info["z_end"] % 8 == 0 and sparse_info["z_end"] % 10 == 0 :

        msg = (
            f"SPARSE last z_end={sparse_info['z_end']} "
            f"(divisible by 10)"
        )

        print(f"[PROBLEM] {msg}")

        problems.append((patient, msg))

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n")
print("=" * 90)
print("FINAL PROBLEM SUMMARY")
print("=" * 90)

if len(problems) == 0:

    print("No problems found.")

else:

    for patient, msg in problems:

        print(f"{patient}: {msg}")

print("\nDone.")