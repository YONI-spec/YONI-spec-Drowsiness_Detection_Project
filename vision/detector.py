import cv2
import mediapipe as mp
import math
import time
import platform

if platform.system() == "Windows":
    import winsound


class DrowsinessDetector:
    def __init__(self):
        # Initialiser le module Face Mesh de MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            # False (pour le flux vidéo)
            static_image_mode=False,
            # 1 pour un seul conducteur
            max_num_faces=1,
            # True (pour la précision des yeux)
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

        # Historique EAR pour le lissage
        self.ear_history = []
        # Compteur de frames avec yeux fermes
        self.compteur_yeux = 0
        # Horodatage de la derniere alerte
        self.last_alert_time = 0

    def process_frame(self, frame):
        # Amelioration luminosite (optionnelle mais correcte)
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=20)
        # Conversion en RGB pour MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0]
        return None

    def extract_landmarks(self, face_landmarks, indices, largeur, hauteur):
        """Transforme les points normalises en coordonnees pixels."""
        points = []
        for idx in indices:
            point_n = face_landmarks.landmark[idx]
            cx = int(point_n.x * largeur)
            cy = int(point_n.y * hauteur)
            points.append((cx, cy))
        return points

    def dist(self, p1, p2):
        """Distance euclidienne entre deux points."""
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def calculer_ear(self, points):
        """Calcule l'Eye Aspect Ratio."""
        v1 = self.dist(points[1], points[5])
        v2 = self.dist(points[2], points[4])
        h = self.dist(points[0], points[3])
        return (v1 + v2) / (2.0 * h)

    def calculer_mar(self, points):
        """
        Calcule le Mouth Aspect Ratio sur 8 points.
        points[0] = coin gauche, points[4] = coin droit
        points[1], points[2], points[3] = lèvre superieure (3 points)
        points[5], points[6], points[7] = lèvre inferieure (3 points)
        """
        # Distances verticales sur 3 paires de points
        v1 = self.dist(points[1], points[7])
        v2 = self.dist(points[2], points[6])
        v3 = self.dist(points[3], points[5])
        # Distance horizontale entre les coins
        h = self.dist(points[0], points[4])
        return (v1 + v2 + v3) / (3.0 * h)

    def jouer_alerte(self):
        """Joue un bip sonore de maniere portable selon l'OS."""
        if platform.system() == "Windows":
            winsound.Beep(1000, 500)
        else:
            # Bip terminal universel sur Linux/macOS
            print("\a", end="", flush=True)

    def traiter_alertes(self, frame, ear_smooth, mar, current_time):
        """Applique la logique d'alerte yeux et bouche sur la frame."""

        # Logique d'alerte Yeux
        if ear_smooth < EAR_THRESHOLD:
            self.compteur_yeux += 1
            if self.compteur_yeux >= CONSECUTIVE_FRAMES:
                if current_time - self.last_alert_time > 2:
                    self.jouer_alerte()
                    self.last_alert_time = current_time

                cv2.putText(frame, "DANGER : SOMNOLENCE !", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            self.compteur_yeux = 0

        # Logique d'alerte Bouche
        if mar > MAR_THRESHOLD:
            if current_time - self.last_alert_time > 2:
                self.jouer_alerte()
                self.last_alert_time = current_time

            cv2.putText(frame, "ALERTE : BAILLEMENT !", (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    def close(self):
        """Libere les ressources MediaPipe."""
        self.face_mesh.close()


# CONFIGURATION ET SEUILS
EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.7
CONSECUTIVE_FRAMES = 30  # Environ 1 seconde a 30 FPS

# INITIALISATION
detecteur = DrowsinessDetector()
cap = cv2.VideoCapture(0)

# Indices MediaPipe
INDICES_OEIL_GAUCHE = [362, 385, 387, 263, 373, 380]
INDICES_OEIL_DROIT = [33, 160, 158, 133, 153, 144]

# 8 points pour un MAR standard
# coins gauche/droit + 3 points levre superieure + 3 points levre inferieure
INDICES_BOUCHE = [78, 81, 13, 311, 308, 178, 14, 402]

print("Appuyez sur 'q' pour quitter.")

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        hauteur, largeur, _ = frame.shape
        face_landmarks = detecteur.process_frame(frame)

        if face_landmarks:
            # 1. Extraction et calcul EAR
            pts_g = detecteur.extract_landmarks(face_landmarks, INDICES_OEIL_GAUCHE, largeur, hauteur)
            pts_d = detecteur.extract_landmarks(face_landmarks, INDICES_OEIL_DROIT, largeur, hauteur)

            ear_g = detecteur.calculer_ear(pts_g)
            ear_d = detecteur.calculer_ear(pts_d)
            ear_moyen = (ear_g + ear_d) / 2.0

            # Lissage de l'EAR sur les 5 dernieres frames
            detecteur.ear_history.append(ear_moyen)
            if len(detecteur.ear_history) > 5:
                detecteur.ear_history.pop(0)
            ear_smooth = sum(detecteur.ear_history) / len(detecteur.ear_history)

            current_time = time.time()

            # 2. Extraction et calcul MAR
            pts_b = detecteur.extract_landmarks(face_landmarks, INDICES_BOUCHE, largeur, hauteur)
            mar = detecteur.calculer_mar(pts_b)

            # 3. Gestion des alertes
            detecteur.traiter_alertes(frame, ear_smooth, mar, current_time)

            # Debug affichage
            cv2.putText(frame, f"EAR: {ear_smooth:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Driver Monitoring System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Liberation des ressources dans tous les cas, meme en cas d'exception
    cap.release()
    cv2.destroyAllWindows()
    detecteur.close()