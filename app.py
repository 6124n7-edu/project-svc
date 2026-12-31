import io
import json
import os
import threading
import time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

from sortasi_kopi_mvp import analyze_frame

app = Flask(__name__)

UPLOAD_DIR = os.path.join("outputs", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

latest_live_summary = {
    "total_beans": 0,
    "counts": {"Normal": 0, "Biji Hitam": 0, "Biji Pecah": 0},
    "defect_rate_pct": 0.0,
    "qc_status": "Menunggu Kamera",
    "median_area_px": 0.0,
}
live_lock = threading.Lock()


def parse_params(source):
    def _int(key, default):
        try:
            return int(source.get(key, default))
        except (TypeError, ValueError):
            return default

    return {
        "min_area": max(50, _int("min_area", 400)),
        "max_area": max(500, _int("max_area", 12000)),
        "dark_v_thresh": max(0, min(255, _int("dark_v_thresh", 55))),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    file = request.files.get("image")
    if not file or file.filename == "":
        return jsonify({"error": "Pilih gambar terlebih dahulu."}), 400

    params = parse_params(request.form)
    raw_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Format gambar tidak dikenali."}), 400

    annotated, summary = analyze_frame(frame, **params)

    safe_name = os.path.splitext(os.path.basename(file.filename))[0]
    cv2.imwrite(os.path.join(UPLOAD_DIR, f"{safe_name}_annotated.png"), annotated)
    with open(os.path.join(UPLOAD_DIR, f"{safe_name}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _, buf = cv2.imencode(".png", annotated)
    resp = Response(buf.tobytes(), mimetype="image/png")
    resp.headers["X-QC-Summary"] = json.dumps(summary, ensure_ascii=False)
    return resp


@app.route("/api/export-csv", methods=["POST"])
def api_export_csv():
    data = request.get_json(silent=True) or {}
    counts = data.get("counts", {})
    csv_text = (
        "total_beans,normal,biji_hitam,biji_pecah,defect_rate_pct,qc_status\n"
        f"{data.get('total_beans', 0)},"
        f"{counts.get('Normal', 0)},"
        f"{counts.get('Biji Hitam', 0)},"
        f"{counts.get('Biji Pecah', 0)},"
        f"{data.get('defect_rate_pct', 0)},"
        f"\"{data.get('qc_status', '')}\"\n"
    )
    return send_file(
        io.BytesIO(csv_text.encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="ringkasan_qc_robusta.csv",
    )


def generate_mjpeg(camera_index, params):
    global latest_live_summary
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, summary = analyze_frame(frame, **params)
            with live_lock:
                latest_live_summary = summary
            ok_jpg, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok_jpg:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            time.sleep(0.03)
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    camera_index = int(request.args.get("camera", 0))
    params = parse_params(request.args)
    return Response(
        generate_mjpeg(camera_index, params),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/live_summary")
def api_live_summary():
    with live_lock:
        return jsonify(latest_live_summary)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)