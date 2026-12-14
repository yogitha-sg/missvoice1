import cv2
import pyttsx3
import threading
import queue
from ai.detection_service import DetectionService

class TTSWorker:
    def __init__(self, rate=150):
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.rate = rate
        self.thread.start()

    def _run(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        while True:
            text = self.queue.get()
            if text:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS Error]: {e}")
            self.queue.task_done()

    def speak(self, text):
        if text and text.strip():
            self.queue.put(text.strip())

def main():
    service = DetectionService()
    tts = TTSWorker()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n" + "=" * 55)
    print(" MissVoice 4.0 (YOLO + MediaPipe Pose Verification) ")
    print(" - Place hand on stomach: triggers STOMACH")
    print(" - Place hand on face/chest: rejected (NOT STOMACH)")
    print(" - Press 'c' to clear | 's' to speak sentence | 'q' to quit")
    print("=" * 55 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        annotated_frame, stable_sign, is_new = service.process_frame(frame)

        if is_new and stable_sign:
            print(f"[Recognized]: {stable_sign}")
            tts.speak(stable_sign)

        # UI Overlay Banner
        cv2.rectangle(annotated_frame, (0, h - 80), (w, h), (20, 20, 20), -1)
        sentence = service.get_sentence()
        cv2.putText(annotated_frame, f"Sentence: {sentence}", (20, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Live: {stable_sign or '--'} | [C]lear | [S]peak | [Q]uit",
                    (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("MissVoice 4.0 - Spatial Verification", annotated_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            service.clear_sentence()
        elif key == ord('s'):
            full_txt = service.get_sentence()
            if full_txt:
                tts.speak(full_txt)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()