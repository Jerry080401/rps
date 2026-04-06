import cv2
import os

LABELS = {'s': 'scissors', 'r': 'rock', 'p': 'paper', 'n': 'ng'}
DATA_DIR = 'dataset'

for label in LABELS.values():
    os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)

camera = cv2.VideoCapture(0)
fps = camera.get(cv2.CAP_PROP_FPS) or 30
w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

counts = {label: len(os.listdir(os.path.join(DATA_DIR, label))) for label in LABELS.values()}

recording = None  # 目前正在錄的類別
writer = None

print("操作說明：")
print("  s = 錄剪刀 (scissors)")
print("  r = 錄石頭 (rock)")
print("  p = 錄布   (paper)")
print("  n = 錄 NG")
print("  按同一個鍵停止錄影")
print("  q = 離開")

while True:
    success, img = camera.read()

    if success:
        img = cv2.flip(img, 1)

        if writer:
            writer.write(img)

        # 顯示各類別影片數量
        info = ' | '.join(f'{label}: {counts[label]}' for label in LABELS.values())
        cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 錄影中提示
        if recording:
            cv2.putText(img, f'REC [{recording}]', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        cv2.imshow('Collect Dataset (s/r/p/n to record, q to quit)', img)

    k = cv2.waitKey(1) & 0xFF

    if k == ord('q'):
        break
    elif k != 255 and chr(k) in LABELS:
        label = LABELS[chr(k)]

        if recording == label:
            # 停止錄影
            writer.release()
            writer = None
            recording = None
            print(f'[{label}] 錄影結束')
        else:
            # 如果正在錄另一個，先停掉
            if writer:
                writer.release()
                print(f'[{recording}] 錄影結束')

            # 開始新錄影
            filename = os.path.join(DATA_DIR, label, f'{counts[label]:04d}.mp4')
            writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
            recording = label
            counts[label] += 1
            print(f'[{label}] 錄影開始: {filename}')

if writer:
    writer.release()

camera.release()
cv2.destroyAllWindows()
print("收集完成！", {label: counts[label] for label in LABELS.values()})
