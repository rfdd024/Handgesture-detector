"""
Sistem Pengenalan Bahasa Isyarat Indonesia
"""

import cv2 #input kamera + manipulasi/gambar UI + tampilkan window
import mediapipe as mp #deteksi hand landmarks & handedness untuk mengekstrak posisi jari
import numpy as np #utilitas array (standby untuk operasi gambar)
import time #timing & FPS.
import threading #jalankan TTS tanpa menghalangi loop video
from collections import deque, Counter 
    #deque menyimpan history gesture (sliding window) untuk voting/stabilisasi
#Counter menghitung frekuensi gesture di history untuk menentukan gesture paling sering (confidence).

# Import TTS (Google TTS)
try:
    #pembuatan & pemutaran audio TTS (Google) via file sementara
    import gtts
    import pygame
    import io
    import tempfile
    import os
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    
# Fallback ke pyttsx3 jika Google TTS tidak tersedia
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# ========== KONFIGURASI ==========
WINDOW_NAME = "Pengenalan Bahasa Isyarat Indonesia"
CONFIDENCE_THRESHOLD = 0.3
STABILITY_FRAMES = 1
MAX_HISTORY = 3
SPEAK_COOLDOWN = 0.0

# Warna UI (BGR format)
COLOR_PRIMARY = (50, 150, 50)      # Hijau
COLOR_SECONDARY = (200, 200, 200)  # Abu-abu terang
COLOR_ACCENT = (0, 255, 255)       # Kuning
COLOR_TEXT = (255, 255, 255)       # Putih
COLOR_BACKGROUND = (40, 40, 40)    # Abu-abu gelap

# ========== INISIALISASI MEDIAPIPE ==========
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ========== TTS SETUP ==========
if GTTS_AVAILABLE:
    # Inisialisasi pygame untuk audio playback
    pygame.mixer.init()
    
    def speak_async(text):
        def speak():
            try:
                # Buat Google TTS
                tts = gtts.gTTS(text=text, lang='id', slow=False)
                
                # Simpan ke temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
                    tts.save(tmp_file.name)
                    
                    # Play audio dengan pygame
                    pygame.mixer.music.load(tmp_file.name)
                    pygame.mixer.music.play()
                    
                    # Wait sampai selesai
                    while pygame.mixer.music.get_busy():
                        pygame.time.wait(100)
                    
                    # Hapus temporary file
                    os.unlink(tmp_file.name)
            except Exception as e:
                print(f"[TTS Error] {e}")
        
        threading.Thread(target=speak, daemon=True).start()
        
elif PYTTSX3_AVAILABLE:
    # Fallback ke pyttsx3
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 160)
    tts_engine.setProperty('volume', 0.9)
    
    def speak_async(text):
        def speak():
            try:
                tts_engine.say(text)
                tts_engine.runAndWait()
            except:
                pass
        threading.Thread(target=speak, daemon=True).start()
else:
    def speak_async(text):
        print(f"[VOICE] {text}")

# ========== GESTURE DETECTION ==========
class GestureDetector:
    def __init__(self):
        self.gesture_map = {
            "Namaku": "Namaku",
            "Fid": "Fid", 
            "Salam kenal": "Salam kenal",
            "Halo semuanya": "Halo semuanya",
            "Terima kasih": "Terima kasih",
            "I Love You": "I Love You"
        }
    
    def is_finger_up(self, landmarks, finger_tips, finger_pips, handedness):
        """Deteksi jari terangkat dengan akurasi tinggi"""
        results = {}
        
        # Jempol (berbeda karena orientasi horizontal)
        if handedness == "Right":
            results["thumb"] = landmarks[4].x > landmarks[3].x
        else:
            results["thumb"] = landmarks[4].x < landmarks[3].x
            
        # Jari lainnya (vertikal)
        results["index"] = landmarks[8].y < landmarks[6].y
        results["middle"] = landmarks[12].y < landmarks[10].y
        results["ring"] = landmarks[16].y < landmarks[14].y
        results["pinky"] = landmarks[20].y < landmarks[18].y
        
        return results
    
    def detect_gesture(self, hand_landmarks_list, handedness_list):
        """Deteksi gesture berdasarkan kombinasi jari"""
        if not hand_landmarks_list:
            return None
            
        # Analisis tangan pertama
        landmarks = hand_landmarks_list[0].landmark
        handedness = handedness_list[0].classification[0].label
        fingers = self.is_finger_up(landmarks, None, None, handedness)
        
        # Pattern matching untuk gesture
        thumb, index, middle, ring, pinky = (
            fingers["thumb"], fingers["index"], fingers["middle"], 
            fingers["ring"], fingers["pinky"]
        )
        
        # Prioritas deteksi
        if thumb and index and not middle and not ring and pinky:
            return "I Love You"
        
        # Cek dua tangan untuk "Terima kasih"
        if len(hand_landmarks_list) >= 2:
            landmarks2 = hand_landmarks_list[1].landmark
            handedness2 = handedness_list[1].classification[0].label
            fingers2 = self.is_finger_up(landmarks2, None, None, handedness2)
            
            if all(fingers.values()) and all(fingers2.values()):
                return "Terima kasih"
        
        # Gesture satu tangan
        if all(fingers.values()):
            return "Halo semuanya"
        elif thumb and not index and not middle and not ring and pinky:
            return "Salam kenal"
        elif thumb and not any([index, middle, ring, pinky]):
            return "Namaku"
        elif not thumb and not index and not middle and not ring and pinky:
            return "Fid"
            
        return None

# ========== STABILITAS GESTURE ==========
class GestureStabilizer:
    def __init__(self, max_history=MAX_HISTORY):
        self.history = deque(maxlen=max_history)
        self.last_stable = None
        self.stability_count = 0
        
    def update(self, gesture):
        self.history.append(gesture)
        
        if not self.history:
            return None, 0.0
            
        # Voting untuk gesture paling sering
        valid_gestures = [g for g in self.history if g is not None]
        if not valid_gestures:
            return None, 0.0
            
        counter = Counter(valid_gestures)
        most_common = counter.most_common(1)[0]
        gesture_name, count = most_common
        confidence = count / len(self.history)
        
        # Update stabilitas
        if gesture_name == self.last_stable:
            self.stability_count += 1
        else:
            self.stability_count = 1
            self.last_stable = gesture_name
            
        return gesture_name, confidence

# ========== UI RENDERER ==========
class UIRenderer:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        
    def draw_header(self, frame, gesture, confidence, fps):
        """Header dengan info minimal"""
        # Background header transparan
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 50), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # Title di kiri
        cv2.putText(frame, "Bahasa Isyarat", (20, 30), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.7, COLOR_TEXT, 1)
        
        # FPS di kanan
        cv2.putText(frame, f"FPS: {fps:.1f}", (self.width - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_SECONDARY, 1)
        
        return frame
    
    def draw_gesture_display(self, frame, gesture, confidence, is_stable):
        """Display gesture di pojok kiri atas"""
        if not gesture:
            return
            
        # Ukuran dan posisi box di pojok kiri atas (diperbesar)
        box_width = min(250, self.width - 40)
        box_height = 70
        x = 15
        y = 55
        
        # Warna selalu hijau untuk gesture terdeteksi
        box_color = COLOR_PRIMARY
        border_color = (0, 255, 0)
        text_color = COLOR_TEXT
        
        # Background box dengan shadow
        cv2.rectangle(frame, (x+3, y+3), (x+box_width+3, y+box_height+3), 
                     (0, 0, 0), -1)  # Shadow
        cv2.rectangle(frame, (x, y), (x+box_width, y+box_height), 
                     box_color, -1)
        cv2.rectangle(frame, (x, y), (x+box_width, y+box_height), 
                     border_color, 3)
        
        # Text gesture dengan ukuran yang disesuaikan agar tidak keluar box
        font_scale = min(0.9, (box_width - 20) / (len(gesture) * 12))
        if len(gesture) > 10:  # Untuk text panjang seperti "Halo semuanya"
            font_scale = max(0.6, font_scale)
        text_size = cv2.getTextSize(gesture, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)[0]
        text_x = x + (box_width - text_size[0]) // 2
        text_y = y + (box_height + text_size[1]) // 2
        
        # Shadow text
        cv2.putText(frame, gesture, (text_x+1, text_y+1), 
                   cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), 1)
        cv2.putText(frame, gesture, (text_x, text_y), 
                   cv2.FONT_HERSHEY_DUPLEX, font_scale, text_color, 1)
        
        # Hapus confidence bar untuk tampilan lebih bersih
    
    def draw_instructions(self, frame):
        """Tidak menampilkan instruksi apapun"""
        pass
    
    def draw_footer(self, frame):
        """Footer dengan background transparan"""
        # Background footer transparan
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, self.height - 40), (self.width, self.height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        footer_text = "[Q] Keluar"
        cv2.putText(frame, footer_text, (20, self.height - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_SECONDARY, 1)

# ========== MAIN APPLICATION ==========
def main():
    print("Memulai Sistem Pengenalan Bahasa Isyarat Indonesia...")
    
    # Inisialisasi kamera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses kamera")
        return
    
    # Set resolusi kamera lebih kecil
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
    
    # Inisialisasi komponen
    detector = GestureDetector()
    stabilizer = GestureStabilizer()
    
    # Variabel state
    last_spoken_gesture = None
    last_speak_time = 0
    fps = 0
    prev_time = time.time()
    
    print("Sistem siap! Tekan 'Q' untuk keluar.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip horizontal untuk mirror effect
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        
        # Inisialisasi UI renderer
        ui = UIRenderer(width, height)
        
        # Konversi ke RGB untuk MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        # Deteksi gesture
        current_gesture = None
        if results.multi_hand_landmarks and results.multi_handedness:
            # Gambar landmarks dengan warna profesional
            for hand_landmarks in results.multi_hand_landmarks:
                # Hapus default MediaPipe drawing untuk kontrol penuh warna
                
                # Gambar landmark dengan warna khusus untuk setiap jari
                landmarks = hand_landmarks.landmark
                h, w = frame.shape[:2]
                
                # Pilih warna tunggal untuk semua landmark
                landmark_color = (0, 165, 255)  # Orange dalam BGR
                connection_color = (255, 255, 255)  # Putih untuk connections
                
                # Gambar connections terlebih dahulu
                connections = mp_hands.HAND_CONNECTIONS
                for connection in connections:
                    start_idx = connection[0]
                    end_idx = connection[1]
                    start_point = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
                    end_point = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
                    cv2.line(frame, start_point, end_point, connection_color, 2)
                
                # Gambar semua titik landmark dengan warna orange
                for idx in range(21):  # MediaPipe hand memiliki 21 landmark
                    x = int(landmarks[idx].x * w)
                    y = int(landmarks[idx].y * h)
                    cv2.circle(frame, (x, y), 5, landmark_color, -1)
                    cv2.circle(frame, (x, y), 5, (255, 255, 255), 1)
            
            # Deteksi gesture
            current_gesture = detector.detect_gesture(
                results.multi_hand_landmarks, results.multi_handedness
            )
        
        # Stabilisasi gesture
        stable_gesture, confidence = stabilizer.update(current_gesture)
        is_stable = stabilizer.stability_count >= STABILITY_FRAMES
        
        # Text-to-speech dengan stabilitas untuk menghindari spam
        if stable_gesture and confidence >= CONFIDENCE_THRESHOLD:
            if stable_gesture != last_spoken_gesture:
                speak_async(stable_gesture)
                last_spoken_gesture = stable_gesture
                print(f"[TTS] Speaking: {stable_gesture}")
        
        # Hitung FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if current_time > prev_time else fps
        prev_time = current_time
        
        # Render UI
        frame = ui.draw_header(frame, stable_gesture, confidence, fps)
        ui.draw_gesture_display(frame, current_gesture, confidence, is_stable)
        ui.draw_footer(frame)
        
        # Tampilkan frame
        cv2.imshow(WINDOW_NAME, frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            speak_async("Test suara berhasil")
        elif key == ord('r'):
            stabilizer = GestureStabilizer()
            last_spoken_gesture = None
            print("Reset sistem")
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
            test_gestures = ["Namaku", "Fid", "Salam kenal", "Halo semuanya", "Terima kasih", "I Love You"]
            gesture_idx = int(chr(key)) - 1
            if 0 <= gesture_idx < len(test_gestures):
                speak_async(test_gestures[gesture_idx])
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Sistem ditutup.")

if __name__ == "__main__":
    main()
