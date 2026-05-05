import os
import re


def get_version_folder(base_dir: str, run_name: str, load_run: int = None) -> str:
    """
    Returns a versioned output directory.

    New run  → creates <base_dir>/<run_name>/v<N+1>/ and returns it.
    load_run → returns <base_dir>/<run_name>/v<load_run>/ (must exist).
    """
    run_dir = os.path.join(base_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    if load_run is not None:
        folder = os.path.join(run_dir, f"v{load_run}")
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Version folder not found: {folder}")
        print(f"[file_management] Loading from {folder}")
        return folder

    existing = [
        int(m.group(1))
        for d in os.listdir(run_dir)
        if (m := re.fullmatch(r"v(\d+)", d)) and os.path.isdir(os.path.join(run_dir, d))
    ]
    next_v = max(existing, default=0) + 1
    folder = os.path.join(run_dir, f"v{next_v}")
    os.makedirs(folder, exist_ok=True)
    print(f"[file_management] Output folder: {folder}")
    return folder
