import os
from pathlib import Path

import cv2


DEFAULT_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def count_existing_videos(
    folder: Path, video_exts: tuple[str, ...] = DEFAULT_VIDEO_EXTS
) -> int:
    if not folder.exists():
        return 0
    return len(
        [
            name
            for name in os.listdir(folder)
            if name.lower().endswith(tuple(ext.lower() for ext in video_exts))
        ]
    )


def run_capture_session(
    data_dir: Path,
    labels: dict[str, str],
    camera_index: int = 0,
    window_title: str = "Collect Dataset (key to record, q to quit)",
    mode_title: str | None = None,
    show_counter_prefix: str | None = None,
    video_ext: str = "mp4",
) -> None:
    for label_name in labels.values():
        (data_dir / label_name).mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera. Please check webcam access.")

    fps = camera.get(cv2.CAP_PROP_FPS) or 30
    w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    counts = {label: count_existing_videos(data_dir / label) for label in labels.values()}
    recording = None
    writer = None

    print("=== Capture Mode ===")
    print(f"save path: {data_dir}")
    for key, label_name in labels.items():
        print(f"  {key} = {label_name}")
    print("按同一個鍵停止錄影，q 離開")

    try:
        while True:
            success, img = camera.read()

            if success:
                img = cv2.flip(img, 1)

                if writer:
                    writer.write(img)

                info = " | ".join(f"{label}: {counts[label]}" for label in labels.values())
                if show_counter_prefix:
                    info = f"{show_counter_prefix} | {info}"
                cv2.putText(
                    img,
                    info,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                if mode_title:
                    cv2.putText(
                        img,
                        mode_title,
                        (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (50, 220, 50),
                        2,
                    )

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

                cv2.imshow(window_title, img)

            k = cv2.waitKey(1) & 0xFF

            if k == ord("q"):
                break
            if k != 255 and chr(k) in labels:
                label_name = labels[chr(k)]

                if recording == label_name:
                    writer.release()
                    writer = None
                    recording = None
                    print(f"[{label_name}] 錄影結束")
                else:
                    if writer:
                        writer.release()
                        print(f"[{recording}] 錄影結束")

                    filename = data_dir / label_name / f"{counts[label_name]:04d}.{video_ext}"
                    writer = cv2.VideoWriter(str(filename), fourcc, fps, (w, h))
                    recording = label_name
                    counts[label_name] += 1
                    print(f"[{label_name}] 錄影開始: {filename}")
    finally:
        if writer:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()

    print("收集完成！", {label: counts[label] for label in labels.values()})
