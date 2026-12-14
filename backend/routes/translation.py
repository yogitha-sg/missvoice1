import os
import base64
import json
import cv2
import numpy as np
import pyttsx3
import threading
import queue
from flask import Blueprint, Response, request, jsonify
from ai.detection_service import DetectionService

# Explicitly route under /api/translation
translation_bp = Blueprint('translation', __name__, url_prefix='/api/translation')
detector = DetectionService()


# ----------------- Text-to-Speech Worker Thread -----------------
class TTSWorker:
    def __init__(self, rate=145):
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.rate = rate
        self.thread.start()

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
        except Exception as e:
            print(f"[TTS Init Error]: {e}")
            engine = None

        while True:
            text = self.queue.get()
            if text and engine:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS Error]: {e}")
            self.queue.task_done()

    def speak(self, text):
        if text and text.strip():
            self.queue.put(text.strip())


tts_worker = TTSWorker()

# ----------------- Gemini Client for ISL <-> ASL Translation -----------------
gemini_client = None
gemini_api_key = os.getenv("GEMINI_API_KEY")
if gemini_api_key:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=gemini_api_key.strip())
        print("[INFO] GenAI client initialized for sign syntax translation.")
    except Exception as e:
        print(f"[WARN] Could not initialize GenAI client: {e}")


# ----------------- 1. Switch Active Sign Language (ISL / ASL) -----------------
@translation_bp.route('/set-language', methods=['POST'])
def set_language():
    """Switches between best_ISL.pt and best_ASL.pt live."""
    data = request.get_json(silent=True) or {}
    lang = data.get('language', 'ISL')
    success, message = detector.set_language(lang)
    if success:
        return jsonify({
            "status": "success",
            "language": detector.current_language,
            "message": message
        }), 200
    return jsonify({"status": "error", "message": message}), 400


# ----------------- 2. High-Speed Frame Predictor -----------------
@translation_bp.route('/predict-frame', methods=['POST'])
def predict_frame():
    try:
        data = request.get_json(force=True)
        img_b64 = data.get('image', '')
        if not img_b64:
            return jsonify({"status": "error", "message": "No image data"}), 400

        source_lang = data.get('language', 'ISL').upper()
        target_lang = data.get('target_language', 'English')
        session_id = data.get('session_id', 'default')

        if ',' in img_b64:
            img_b64 = img_b64.split(',')[1]

        img_bytes = base64.b64decode(img_b64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"status": "error", "message": "Failed to decode frame"}), 400

        annotated_frame, sentence, should_speak, current_live_label = detector.process_frame(
            frame,
            source_lang=source_lang,
            target_lang=target_lang,
            session_id=session_id
        )

        detections = []
        if current_live_label and current_live_label != "None":
            detections.append({"label": current_live_label, "confidence": 0.85})

        return jsonify({
            "status": "success",
            "source_language": source_lang,
            "target_language": target_lang,
            "detections": detections,
            "top_label": current_live_label,
            "sentence": sentence,
            "finalized": "(translating...)" not in sentence and not sentence.startswith("No signs")
        }), 200

    except Exception as e:
        print(f"[Inference Error]: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# ----------------- 3. Reset Session Endpoint -----------------
@translation_bp.route('/reset-session', methods=['POST'])
def reset_session():
    """Clears memory buffers on fresh call load."""
    detector.clear_sentence()
    return jsonify({"status": "success", "message": "Session reset successfully"}), 200


# ----------------- 4. ISL <-> ASL Syntax Converter -----------------
@translation_bp.route('/convert-gloss', methods=['POST'])
def convert_gloss():
    """Translates sign glosses between ISL (SOV) and ASL (SVO/Topic-Comment)."""
    data = request.get_json(force=True)
    text = data.get('text', '').strip()
    source_lang = data.get('source', 'ISL').upper()
    target_lang = data.get('target', 'ASL').upper()

    if not text:
        return jsonify({"translated_text": "", "spoken": ""})

    if not gemini_client:
        return jsonify({"translated_text": text, "spoken": text, "fallback": True})

    try:
        prompt = (
            f"You are a professional sign language interpreter specializing in Indian Sign Language (ISL) "
            f"and American Sign Language (ASL). Translate the following gloss/meaning from {source_lang} syntax "
            f"to natural {target_lang} gloss and plain conversational English.\n"
            f"Input text: '{text}'\n"
            f"Return ONLY a clean JSON object with this exact structure:\n"
            f"{{\"gloss\": \"<TRANSLATED_GLOSS>\", \"spoken\": \"<PLAIN_SPOKEN_TEXT>\"}}"
        )

        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )

        raw_res = response.text.replace('```json', '').replace('```', '').strip()
        parsed = json.loads(raw_res)
        return jsonify(parsed)
    except Exception as e:
        return jsonify({"translated_text": text, "spoken": text, "error": str(e)})


# ----------------- 5. Camera Stream & Management -----------------
def generate_frames():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            success, frame = cap.read()
            if not success or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            annotated_frame, sentence, should_speak, current_live_label = detector.process_frame(frame)

            if should_speak and sentence and not sentence.startswith("No signs translated"):
                tts_worker.speak(sentence)

            ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ret:
                continue

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        cap.release()


@translation_bp.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@translation_bp.route('/status', methods=['GET'])
def get_status():
    sentence = detector.get_sentence()
    latest_sign = detector.last_confirmed_sign or "None"
    return jsonify({
        "language": detector.current_language,
        "detected_sign": latest_sign,
        "sentence": sentence
    })


@translation_bp.route('/speak', methods=['POST'])
def manual_speak():
    sentence = detector.get_sentence()
    if sentence and not sentence.startswith("No signs translated") and "(translating" not in sentence:
        tts_worker.speak(sentence)
        return jsonify({"status": "success", "spoken": sentence}), 200
    return jsonify({"status": "empty"}), 200


@translation_bp.route('/clear', methods=['POST'])
def clear():
    detector.clear_sentence()
    return jsonify({"status": "cleared", "sentence": "No signs translated yet..."}), 200