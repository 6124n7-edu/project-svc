import argparse
import json
import os
import cv2
import numpy as np


def analyze_frame(frame_bgr, min_area=400, max_area=12000, dark_v_thresh=55):
    """Segment beans on a contrasting tray and classify into simple QC labels."""
    output = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    counts = {"Normal": 0, "Biji Hitam": 0, "Biji Pecah": 0}
    valid_contours = []
    areas = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            valid_contours.append((cnt, area))
            areas.append(area)

    median_area = float(np.median(areas)) if areas else 0.0

    for cnt, area in valid_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        roi_hsv = hsv[y : y + h, x : x + w]
        mean_v = float(np.mean(roi_hsv[:, :, 2])) if roi_hsv.size else 0.0

        if mean_v < dark_v_thresh:
            label = "Biji Hitam"
            color = (0, 0, 255)
        elif median_area > 0 and area < 0.55 * median_area:
            label = "Biji Pecah"
            color = (0, 165, 255)
        else:
            label = "Normal"
            color = (0, 180, 0)

        counts[label] += 1
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        cv2.putText(output, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    total = sum(counts.values())
    defect = counts["Biji Hitam"] + counts["Biji Pecah"]
    defect_rate = (defect / total * 100.0) if total else 0.0
    status = "Lolos QC" if (total > 0 and defect_rate <= 15.0) else "Perlu Sortasi Ulang"

    summary = {
        "total_beans": total,
        "counts": counts,
        "defect_rate_pct": round(defect_rate, 2),
        "qc_status": status,
        "median_area_px": round(median_area, 1),
    }
    return output, summary


def run_image(image_path, out_dir="outputs"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    os.makedirs(out_dir, exist_ok=True)
    annotated, summary = analyze_frame(img)

    base = os.path.splitext(os.path.basename(image_path))[0]
    out_img = os.path.join(out_dir, f"{base}_annotated.png")
    out_json = os.path.join(out_dir, f"{base}_summary.json")

    cv2.imwrite(out_img, annotated)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {out_img}")


def run_webcam(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, _ = analyze_frame(frame)
        cv2.imshow("SVC Robusta QC - Live", annotated)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if args.webcam:
        run_webcam(args.camera)
    elif args.image:
        run_image(args.image)