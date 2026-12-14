import os
import time
import math
import cv2
import threading
from collections import deque, Counter
from ultralytics import YOLO
from google import genai
from dotenv import load_dotenv

load_dotenv()


class SessionState:
    """Isolated per-session state so concurrent ISL and ASL users do not collide."""
    def __init__(self, buffer_len=4):
        self.pred_buffer = deque(maxlen=buffer_len)
        self.box_history = deque(maxlen=4)
        self.prev_center = None
        self.last_open_hand_time = 0.0
        self.tokens = []
        self.current_sentence = "No signs translated yet..."
        self.last_confirmed_sign = None
        self.is_holding_current_sign = False
        self.last_detection_timestamp = time.time()
        self.is_calling_gemini = False
        self.pending_speech = False
        self.sentence_finalized = False

    def clear(self):
        self.tokens.clear()
        self.current_sentence = "No signs translated yet..."
        self.last_confirmed_sign = None
        self.pred_buffer.clear()
        self.box_history.clear()
        self.prev_center = None
        self.last_open_hand_time = 0.0
        self.is_holding_current_sign = False
        self.is_calling_gemini = False
        self.pending_speech = False
        self.sentence_finalized = False


class DetectionService:
    # Intent-driven dynamic gestures exempt from the mid-air velocity skip gate
    DYNAMIC_SIGNS = {"HELLO", "TAKE", "GIVE", "COME", "LEFT", "RIGHT"}

    # Mutually exclusive spatial & motion buckets
    BUCKET_FACIAL_HEAD = {"EYES", "EYE", "NOSE", "MOUTH", "EAR", "HEAD", "FEVER", "DIZZY"}
    BUCKET_TORSO_ZONES = {"THROAT", "PAIN", "STOMACH", "MEDICINE"}
    BUCKET_FIST_TRAJECTORY = {"YES", "YOU", "TAKE", "GIVE"}
    BUCKET_DIRECTIONAL = {"LEFT", "RIGHT"}

    def __init__(self, conf_thresh=0.45, buffer_len=4):
        self.conf_thresh = conf_thresh
        self.buffer_len = buffer_len
        self.current_language = "ISL"
        self.sessions = {}
        self.sessions_lock = threading.Lock()

        api_key = os.getenv("GEMINI_API_KEY")
        self.ai_client = genai.Client(api_key=api_key.strip()) if api_key else None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        isl_path = os.path.join(base_dir, "models", "best_ISL.pt")
        asl_path = os.path.join(base_dir, "models", "best_ASL.pt")

        self.models = {}
        if os.path.exists(isl_path):
            self.models["ISL"] = YOLO(isl_path)
            print(f"[INFO] Loaded ISL Classes: {self.models['ISL'].names}")
        if os.path.exists(asl_path):
            self.models["ASL"] = YOLO(asl_path)
            print(f"[INFO] Loaded ASL Classes: {self.models['ASL'].names}")

        if not self.models:
            raise FileNotFoundError("Neither best_ISL.pt nor best_ASL.pt was found in ai/models/!")

        self.pose_model = YOLO("yolov8n-pose.pt")
        self.auto_translate_delay = 1.0

    def _get_session(self, session_id="default"):
        with self.sessions_lock:
            if session_id not in self.sessions:
                self.sessions[session_id] = SessionState(self.buffer_len)
            return self.sessions[session_id]

    def set_language(self, lang, session_id="default"):
        lang = lang.upper().strip()
        if lang not in self.models:
            return False, f"Model for {lang} is not loaded."
        self.current_language = lang
        self._get_session(session_id).clear()
        return True, f"Switched to {lang}"

    def _find_label(self, class_names, target_upper):
        """Preserves exact model class casing (e.g., 'TAKE' vs 'pain' vs 'eyes')."""
        for v in class_names.values():
            if str(v).strip().upper() == target_upper:
                return str(v).strip()
        return None

    def _extract_pose_anchors(self, frame):
        """Extracts COCO 17 keypoints and returns normalized anatomical anchors."""
        pose_res = self.pose_model.predict(frame, imgsz=320, conf=0.35, verbose=False)
        if not pose_res or pose_res[0].keypoints is None or len(pose_res[0].keypoints.data) == 0:
            return None

        kpts = pose_res[0].keypoints.data[0].cpu().numpy()
        nose_pt, leye_pt, reye_pt = kpts[0], kpts[1], kpts[2]
        lear_pt, rear_pt = kpts[3], kpts[4]
        lsh_pt, rsh_pt = kpts[5], kpts[6]
        lwr_pt, rwr_pt = kpts[9], kpts[10]

        if nose_pt[2] < 0.35:
            return None

        nose_x, nose_y = float(nose_pt[0]), float(nose_pt[1])
        eye_pts = [(float(p[0]), float(p[1])) for p in (leye_pt, reye_pt) if p[2] >= 0.35]
        ear_pts = [(float(p[0]), float(p[1])) for p in (lear_pt, rear_pt) if p[2] >= 0.35]
        sh_pts = [(float(p[0]), float(p[1])) for p in (lsh_pt, rsh_pt) if p[2] >= 0.35]

        eye_y = sum(p[1] for p in eye_pts) / len(eye_pts) if eye_pts else (nose_y - 20.0)
        face_unit = max(nose_y - eye_y, 14.0)

        if len(sh_pts) == 2:
            shoulder_y = (sh_pts[0][1] + sh_pts[1][1]) / 2.0
            shoulder_w = max(abs(sh_pts[0][0] - sh_pts[1][0]), face_unit * 3.0)
        elif len(sh_pts) == 1:
            shoulder_y = sh_pts[0][1]
            shoulder_w = face_unit * 4.5
        else:
            shoulder_y = nose_y + face_unit * 3.2
            shoulder_w = face_unit * 4.5

        wrists_valid = lwr_pt[2] >= 0.35 and rwr_pt[2] >= 0.35
        wrist_dist = (
            math.hypot(float(lwr_pt[0]) - float(rwr_pt[0]), float(lwr_pt[1]) - float(rwr_pt[1]))
            if wrists_valid else None
        )

        return {
            "nose": (nose_x, nose_y),
            "eyes": eye_pts,
            "ears": ear_pts,
            "eye_y": eye_y,
            "face_unit": face_unit,
            "shoulder_y": shoulder_y,
            "shoulder_w": shoulder_w,
            "wrist_dist": wrist_dist,
            "l_wrist": (float(lwr_pt[0]), float(lwr_pt[1])) if lwr_pt[2] >= 0.35 else None,
            "r_wrist": (float(rwr_pt[0]), float(rwr_pt[1])) if rwr_pt[2] >= 0.35 else None,
        }

    def _apply_pose_refinement(self, session, frame, raw_sign, box, class_names, candidates, active_lang):
        """
        Single-pass, mutually exclusive YOLOv8-Pose refinement.
        Each sign enters AT MOST ONE bucket and never gets overwritten twice.
        """
        now = time.time()
        sign_upper = raw_sign.strip().upper()
        cand_uppers = {lbl.strip().upper() for lbl, _, _ in candidates}

        x1, y1, x2, y2 = box
        box_w = max(float(x2 - x1), 1.0)
        box_h = max(float(y2 - y1), 1.0)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        area = box_w * box_h

        # Track open-hand timestamp strictly for TAKE / GIVE depth-pull disambiguation
        if sign_upper == "MEDICINE":
            session.last_open_hand_time = now

        # Update trajectory history for trajectory-based buckets
        if sign_upper in (self.BUCKET_FIST_TRAJECTORY | self.BUCKET_DIRECTIONAL):
            session.box_history.append((cx, cy, area))
        else:
            session.box_history.clear()

        # =====================================================================
        # BUCKET C: Compact Fist vs. Pointing & Depth Trajectory (yes, you, TAKE, give)
        # =====================================================================
        if sign_upper in self.BUCKET_FIST_TRAJECTORY:
            # 1. If YOLO already predicts TAKE or give directly with strong confidence, trust it
            if sign_upper in {"TAKE", "GIVE"}:
                return raw_sign

            aspect_ratio = box_w / box_h

            # 2. Pointing index finger ('you') has an elongated aspect ratio (< 0.72)
            if sign_upper == "YOU" and aspect_ratio < 0.72:
                return raw_sign

            if len(session.box_history) < 3:
                return None  # Wait 3 frames to confirm stationary hold vs pulling motion

            yes_lbl = self._find_label(class_names, "YES") or raw_sign
            take_lbl = self._find_label(class_names, "TAKE")
            give_lbl = self._find_label(class_names, "GIVE")

            # Preceded immediately by open palm ('medicine') -> reach-and-pull ('TAKE')
            if take_lbl and (now - session.last_open_hand_time) < 1.2:
                if session.tokens and session.tokens[-1].strip().upper() == "MEDICINE":
                    session.tokens.pop()
                session.last_open_hand_time = 0.0
                return take_lbl

            s_cx, s_cy, s_area = session.box_history[0]
            e_cx, e_cy, e_area = session.box_history[-1]
            shift = math.hypot(e_cx - s_cx, e_cy - s_cy)
            area_ratio = (e_area - s_area) / max(s_area, 1.0)

            if give_lbl and "GIVE" in cand_uppers and area_ratio > 0.16:
                return give_lbl
            if take_lbl and "TAKE" in cand_uppers and (area_ratio < -0.15 or shift > 30.0):
                return take_lbl

            return yes_lbl
            
        # =====================================================================
        # BUCKET D: Directional Lateral Sweep (left vs right)
        # =====================================================================
        if sign_upper in self.BUCKET_DIRECTIONAL:
            if len(session.box_history) >= 3:
                dx = session.box_history[-1][0] - session.box_history[0][0]
                if abs(dx) > 22.0:
                    # Webcam feed is typically unmirrored or mirrored consistently with model training;
                    # preserve raw prediction unless strong opposite candidate exists
                    opp_upper = "RIGHT" if sign_upper == "LEFT" else "LEFT"
                    opp_lbl = self._find_label(class_names, opp_upper)
                    if opp_lbl and opp_upper in cand_uppers and ((sign_upper == "LEFT" and dx > 25.0) or (sign_upper == "RIGHT" and dx < -25.0)):
                        return opp_lbl
            return raw_sign

        # =====================================================================
        # BUCKET A & B: Pose-Anchored Spatial Disambiguation
        # =====================================================================
        if sign_upper not in (self.BUCKET_FACIAL_HEAD | self.BUCKET_TORSO_ZONES):
            # Bucket E: All remaining static signs pass straight through untouched
            return raw_sign

        anchors = self._extract_pose_anchors(frame)
        if anchors is None:
            return raw_sign

        nose_x, nose_y = anchors["nose"]
        eye_y = anchors["eye_y"]
        face_unit = anchors["face_unit"]
        shoulder_y = anchors["shoulder_y"]
        shoulder_w = anchors["shoulder_w"]
        tip_x = cx
        tip_y = y1 + box_h * 0.15

        # ---------------------------------------------------------------------
        # BUCKET A: Facial / Head-Anchored Signs (eyes, nose, mouth, ear, head, fever, dizzy)
        # ---------------------------------------------------------------------
        if sign_upper in self.BUCKET_FACIAL_HEAD:
            # 1. Ear proximity check
            if sign_upper == "EAR" and anchors["ears"]:
                return self._find_label(class_names, "EAR") or raw_sign

            # 2. Eyes vs Nose fingertip proximity
            if sign_upper in {"EYES", "EYE", "NOSE"} and anchors["eyes"]:
                dx_nose = abs(tip_x - nose_x)
                dx_eye = min(abs(tip_x - p[0]) for p in anchors["eyes"])
                dy_nose = abs(tip_y - nose_y)
                dy_eye = abs(tip_y - eye_y)

                eye_lbl = self._find_label(class_names, "EYES") or self._find_label(class_names, "EYE") or raw_sign
                nose_lbl = self._find_label(class_names, "NOSE") or raw_sign
                return eye_lbl if (dx_eye < dx_nose and dy_eye <= dy_nose) else nose_lbl

            # 3. Mouth: require fingertip tightly on lips so lower signs stay untouched
            if sign_upper == "MOUTH":
                mouth_y = nose_y + face_unit * 0.65
                is_on_lips = (
                    abs(tip_x - nose_x) <= face_unit * 1.15
                    and abs(tip_y - mouth_y) <= face_unit * 0.55
                    and cy <= nose_y + face_unit * 1.55
                )
                if not is_on_lips and "MEDICINE" in cand_uppers:
                    return self._find_label(class_names, "MEDICINE") or raw_sign
                return self._find_label(class_names, "MOUTH") or raw_sign

            # 4. Dizzy vs Head / Fever
            if sign_upper in {"DIZZY", "HEAD", "FEVER"}:
                dizzy_lbl = self._find_label(class_names, "DIZZY")
                # In front of face / forehead -> dizzy (ASL only)
                if active_lang == "ASL" and dizzy_lbl and (eye_y - face_unit * 1.2) <= cy <= (nose_y + face_unit * 1.2):
                    if sign_upper == "DIZZY" or "DIZZY" in cand_uppers:
                        return dizzy_lbl
                # High above forehead / crown -> keep head or fever untouched
                return raw_sign

            return raw_sign

        # ---------------------------------------------------------------------
        # BUCKET B: Torso / Throat / Stomach Vertical Zones (throat, pain, stomach, medicine)
        # ---------------------------------------------------------------------
        if sign_upper in self.BUCKET_TORSO_ZONES:
            pain_lbl = self._find_label(class_names, "PAIN")
            throat_lbl = self._find_label(class_names, "THROAT")
            stomach_lbl = self._find_label(class_names, "STOMACH")

            # Two-wrist proximity check for 'pain' at chest level
            if (
                pain_lbl
                and anchors["wrist_dist"] is not None
                and anchors["wrist_dist"] < shoulder_w * 0.70
                and anchors["l_wrist"][1] > nose_y + face_unit * 1.2
                and anchors["r_wrist"][1] > nose_y + face_unit * 1.2
                and ("PAIN" in cand_uppers or sign_upper == "MEDICINE")
            ):
                return pain_lbl

            # Throat: hand centered at neck height between chin and collarbone
            if sign_upper == "THROAT" and throat_lbl:
                if (nose_y + face_unit * 1.1) <= cy <= (shoulder_y + face_unit * 0.6):
                    return throat_lbl

            # Stomach: hand positioned low at abdomen level below chest
            if sign_upper == "STOMACH" and stomach_lbl:
                if cy >= shoulder_y + face_unit * 1.5:
                    return stomach_lbl

            # Medicine or Pain at normal chest/palm position -> preserve raw prediction
            return raw_sign

        return raw_sign

    def _call_gemini_api(self, session, tokens_list, source_lang, target_lang):
        words_str = ", ".join(tokens_list)
        src_full = "Indian Sign Language (ISL)" if source_lang == "ISL" else "American Sign Language (ASL)"

        if target_lang in ("ISL", "ASL") and target_lang != source_lang:
            prompt = (
                f"You are a bilingual sign language interpreter bridging {src_full} and {target_lang}. "
                f"Detected {source_lang} signs: [{words_str}]. "
                f"Convert these into natural {target_lang} gloss syntax AND clear English meaning. "
                f"Format strictly as: {target_lang} Gloss: <GLOSS> | English: <SENTENCE>"
            )
        else:
            prompt = (
                f"You are an assistive AI translating {src_full} for a live video call. "
                f"Convert these detected {source_lang} signs into ONE natural, polite English sentence: [{words_str}]. "
                f"Rules: Return ONLY the raw English sentence without quotes or markdown."
            )

        clean_sentence = ""
        try:
            response = self.ai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            clean_sentence = response.text.strip().replace('"', '').replace('\n', ' ')
        except Exception as e:
            print(f"[Gemini Error]: {e}")
            clean_sentence = " ".join(tokens_list).capitalize() + "."
        finally:
            session.current_sentence = clean_sentence
            session.pending_speech = True
            session.sentence_finalized = True
            session.is_calling_gemini = False

    def process_frame(self, frame, source_lang=None, target_lang="English", session_id="default"):
        now = time.time()
        session = self._get_session(session_id)

        active_lang = (source_lang or self.current_language).upper()
        if active_lang not in self.models:
            active_lang = next(iter(self.models.keys()))
        active_model = self.models[active_lang]
        class_names = active_model.names

        results = active_model.predict(frame, conf=self.conf_thresh, imgsz=320, verbose=False)
        detected_sign = None
        best_box = None
        conf_score = 0.0

        if results and len(results[0].boxes) > 0:
            sorted_boxes = sorted(results[0].boxes, key=lambda b: float(b.conf[0]), reverse=True)
            candidates = []
            candidates_log = []
            for b in sorted_boxes:
                c_id = int(b.cls[0])
                c_lbl = str(class_names.get(c_id, c_id)).strip()
                c_val = float(b.conf[0])
                b_coords = tuple(b.xyxy[0].cpu().numpy().astype(int))
                candidates.append((c_lbl, b_coords, c_val))
                candidates_log.append(f"{c_lbl}:{c_val:.2f}")

            raw_sign, best_box, conf_score = candidates[0]
            bx1, by1, bx2, by2 = best_box
            cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

            # Inter-Frame Hand-Stability (Velocity) Gate
            is_fast_transition = False
            if session.prev_center is not None:
                frame_diag = math.hypot(frame.shape[1], frame.shape[0])
                speed_ratio = math.hypot(cx - session.prev_center[0], cy - session.prev_center[1]) / max(frame_diag, 1.0)
                if speed_ratio > 0.085 and raw_sign.upper() not in self.DYNAMIC_SIGNS:
                    is_fast_transition = True
            session.prev_center = (cx, cy)

            if is_fast_transition:
                print(f"[{active_lang}] Transition skipped | Raw: {', '.join(candidates_log)}")
                best_box = None
            else:
                detected_sign = self._apply_pose_refinement(
                    session, frame, raw_sign, best_box, class_names, candidates, active_lang
                )
                if detected_sign is None:
                    best_box = None
                print(f"[{active_lang}] Raw: {', '.join(candidates_log)} -> Final: {detected_sign}")
        else:
            session.box_history.clear()
            session.prev_center = None

        session.pred_buffer.append(detected_sign if detected_sign else "None")

        if len(session.pred_buffer) == self.buffer_len:
            most_common, count = Counter(session.pred_buffer).most_common(1)[0]
            if most_common != "None" and count >= 3:
                if not session.is_holding_current_sign:
                    session.last_confirmed_sign = most_common
                    session.is_holding_current_sign = True
                    session.tokens.append(most_common)
                    session.last_detection_timestamp = now
                    session.sentence_finalized = False
                    session.current_sentence = (
                        f"[{active_lang} -> {target_lang}] " + " -> ".join(session.tokens) + " (translating...)"
                    )
            elif most_common == "None" and count >= 3:
                session.is_holding_current_sign = False

        if (
            session.tokens
            and not session.sentence_finalized
            and not session.is_calling_gemini
            and (now - session.last_detection_timestamp >= self.auto_translate_delay)
        ):
            if self.ai_client:
                session.is_calling_gemini = True
                tokens_copy = list(session.tokens)
                threading.Thread(
                    target=self._call_gemini_api,
                    args=(session, tokens_copy, active_lang, target_lang),
                    daemon=True
                ).start()
            else:
                session.current_sentence = " ".join(session.tokens).capitalize() + "."
                session.sentence_finalized = True

        should_speak = False
        if session.pending_speech:
            should_speak = True
            session.pending_speech = False

        if best_box is not None and detected_sign is not None:
            bx1, by1, bx2, by2 = best_box
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 230, 115), 2)
            cv2.putText(
                frame,
                f"[{active_lang}] {detected_sign} ({conf_score:.2f})",
                (bx1, max(by1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 230, 115),
                2
            )

        current_live_label = f"{detected_sign} ({conf_score:.2f})" if detected_sign else "None"
        return frame, session.current_sentence, should_speak, current_live_label

    def get_sentence(self, session_id="default"):
        return self._get_session(session_id).current_sentence

    def clear_sentence(self, session_id="default"):
        self._get_session(session_id).clear()