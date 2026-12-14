from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT, PathConfig

CAPTURED_DIR = PROJECT_ROOT / "data" / "captured"
WINDOW = "Capture faces"


def clear_old_data() -> None:
    paths = PathConfig()
    targets = [paths.raw_dir, paths.processed_dir, CAPTURED_DIR,
               paths.artifacts_dir, paths.results_dir]
    for target in targets:
        if not target.exists():
            continue
        if target in (paths.raw_dir, paths.processed_dir):
            for item in target.iterdir():
                if item.name == ".gitkeep":
                    continue
                shutil.rmtree(item) if item.is_dir() else item.unlink()
        else:
            shutil.rmtree(target)
        print(f"Cleared: {target}")
    if paths.summary_path.exists():
        paths.summary_path.unlink()


def sanitize(name: str) -> str:
    name = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE).strip("_")
    if not name:
        raise ValueError("Name cannot be empty.")
    return name


def capture(name: str, count: int, interval: float, camera_index: int) -> int:
    out_dir = CAPTURED_DIR / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    cam = cv2.VideoCapture(camera_index)
    if not cam.isOpened():
        print("Could not open the camera. Try --camera 1")
        return 0

    print(f"Capturing {count} photos for '{name}'. Press Q to quit.")

    saved = 0
    last_shot = time.time() + 2.0
    while saved < count:
        ok, frame = cam.read()
        if not ok:
            print("Failed to read from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        display = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        now = time.time()
        wait = last_shot + interval - now
        status = f"{name}: {saved}/{count}"
        if len(faces) == 0:
            status += "  - no face detected"
        elif wait > 0:
            status += f"  - next in {wait:.1f}s"
        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)
        cv2.imshow(WINDOW, display)

        if len(faces) == 1 and wait <= 0:
            saved += 1
            cv2.imwrite(str(out_dir / f"{name}_{saved:02d}.jpg"), frame)
            print(f"Saved {saved}/{count}")
            last_shot = now

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"Done: {saved} photos saved in {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--clear-all", action="store_true")
    args = parser.parse_args()

    if args.clear_all:
        clear_old_data()

    name = args.name or input("Enter your name: ")
    try:
        name = sanitize(name)
    except ValueError as exc:
        sys.exit(str(exc))

    saved = capture(name, args.count, args.interval, args.camera)
    if saved:
        print("\nNext:")
        print("  python -m src.prepare_data --source local --local-dir data/captured --min-faces 10")
        print("  python -m src.preprocess")
        print("  python -m src.tune")


if __name__ == "__main__":
    main()