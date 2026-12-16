"""Real-time webcam face recognition demo using OpenCV and FacePredictor."""

from __future__ import annotations

import cv2

from src.predict import FacePredictor


def main() -> None:
    """Run live webcam recognition loop until the user presses 'q'."""
    predictor = FacePredictor()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open camera")
        return

    print(f"Loaded checkpoint: {predictor.checkpoint_path}")
    print("Press Q to quit")

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                break

            results, display_frame = predictor.predict_frame(frame)
            if not results:
                cv2.putText(
                    display_frame,
                    "No face detected",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow("Face Recognition", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
