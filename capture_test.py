import cv2
import os
from pathlib import Path


LABELS = {"s": "scissors", "r": "rock", "p": "paper", "n": "ng"}
DATA_DIR = Path("dataset_test")


def count_existing_videos(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len(
        [
            name
            for name in os.listdir(folder)
            if name.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]
    )


def main() -> None:
    for label in LABELS.values():
        (DATA_DIR / label).mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera. Please check webcam access.")

    fps = camera.get(cv2.CAP_PROP_FPS) or 30
    w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    counts = {label: count_existing_videos(DATA_DIR / label) for label in LABELS.values()}

    recording = None
    writer = None

    print("=== Test Video Capture ===")
    print("資料會存到 dataset_test/<class>/")
    print("  s = scissors")
    print("  r = rock")
    print("  p = paper")
    print("  n = ng")
    print("按同一個鍵停止錄影，q 離開")

    while True:
        success, img = camera.read()

        if success:
            img = cv2.flip(img, 1)

            if writer:
                writer.write(img)

            info = " | ".join(f"{label}: {counts[label]}" for label in LABELS.values())
            cv2.putText(img, "TEST DATA MODE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 50), 2)
            cv2.putText(img, info, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if recording:
                cv2.putText(
                    img,
                    f"REC [{recording}]",
                    (10, 96),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3,
                )

            cv2.imshow("Capture Test Dataset (s/r/p/n to record, q to quit)", img)

        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break
        if k != 255 and chr(k) in LABELS:
            label = LABELS[chr(k)]

            if recording == label:
                writer.release()
                writer = None
                recording = None
                print(f"[{label}] 錄影結束")
            else:
                if writer:
                    writer.release()
                    print(f"[{recording}] 錄影結束")

                filename = DATA_DIR / label / f"{counts[label]:04d}.mp4"
                writer = cv2.VideoWriter(str(filename), fourcc, fps, (w, h))
                recording = label
                counts[label] += 1
                print(f"[{label}] 錄影開始: {filename}")

    if writer:
        writer.release()

    camera.release()
    cv2.destroyAllWindows()
    print("測試資料收集完成！", {label: counts[label] for label in LABELS.values()})


if __name__ == "__main__":
    main()
