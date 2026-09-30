#!/usr/bin/env python3
"""
face_rl_recognizer.py
======================
Autoreconocimiento facial usando un agente de Reinforcement Learning (Q-learning)
para aprender la POLITICA de decision (aceptar / rechazar), en vez de un umbral fijo.

Por que RL y no solo un umbral fijo de distancia?
--------------------------------------------------
Un sistema clasico calcula la distancia entre el rostro detectado y tu rostro
de referencia, y si es menor a un umbral X dice "sos vos". El problema es que
ese umbral es fijo y no se adapta, y en video tiende a "parpadear" (un frame
dice que si, el siguiente que no, por ruido/iluminacion).

Aca en cambio se define un problema de decision secuencial:
  - Estado:  (bin de distancia al prototipo facial, accion tomada en el frame anterior)
  - Accion:  aceptar (sos vos) / rechazar (no sos vos)
  - Recompensa: +1 si la decision es correcta, -1 si es incorrecta, con un bonus/penalidad
                extra por mantener consistencia temporal cuando corresponde.
Un agente Q-learning aprende, a partir de ejemplos etiquetados (fotos tuyas y de
otras personas), la politica optima que maximiza esa recompensa acumulada. Esto es
un enfoque hibrido: usa vision clasica (Haar Cascade + HOG) para representar la cara,
y RL para aprender CUANDO aceptar esa cara como "vos", en vez de fijar un umbral a mano.

Uso:
    python face_rl_recognizer.py capture --label self --n 30
    python face_rl_recognizer.py capture --label others --n 30
    python face_rl_recognizer.py train
    python face_rl_recognizer.py run-webcam
    python face_rl_recognizer.py run-image --path foto.jpg
"""

import os
import sys
import json
import pickle
import random
import argparse
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuracion general
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")

FACE_SIZE = (64, 64)          # tamano al que se normaliza cada rostro recortado
N_BINS = 15                   # cantidad de bins para discretizar la distancia
MAX_DIST_CALIB_PCTL = 95      # percentil usado para calibrar el rango maximo de distancia

HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ---------------------------------------------------------------------------
# 1. Deteccion + extraccion de features
# ---------------------------------------------------------------------------

class FaceEncoder:
    """Detecta el rostro principal en una imagen y lo convierte en un vector
    de features HOG (Histogram of Oriented Gradients), normalizado."""

    def __init__(self):
        self.detector = cv2.xobjdetect.CascadeClassifier(HAAR_PATH)
        if self.detector.empty():
            raise RuntimeError(f"No se pudo cargar el Haar Cascade en {HAAR_PATH}")
        self.hog = cv2.HOGDescriptor(
            _winSize=FACE_SIZE,
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )

    def detect_largest_face(self, frame_bgr):
        """Devuelve (x, y, w, h) del rostro mas grande detectado, o None."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return None
        # nos quedamos con el rostro de mayor area (mas cercano a la camara)
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return (x, y, w, h)

    def encode_crop(self, gray_crop):
        """Convierte un recorte de rostro en escala de grises (ya crop) a un
        vector HOG normalizado (norma L2 = 1)."""
        resized = cv2.resize(gray_crop, FACE_SIZE)
        resized = cv2.equalizeHist(resized)
        feat = self.hog.compute(resized).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 1e-6:
            feat = feat / norm
        return feat

    def encode_frame(self, frame_bgr):
        """Detecta el rostro principal en el frame y devuelve (feature, bbox)
        o (None, None) si no se detecto ningun rostro."""
        box = self.detect_largest_face(frame_bgr)
        if box is None:
            return None, None
        x, y, w, h = box
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        crop = gray[y:y + h, x:x + w]
        return self.encode_crop(crop), box


# ---------------------------------------------------------------------------
# 2. Agente de Q-learning
# ---------------------------------------------------------------------------

ACTION_REJECT = 0
ACTION_ACCEPT = 1
ACTIONS = [ACTION_REJECT, ACTION_ACCEPT]


@dataclass
class QLearningVerifier:
    n_bins: int = N_BINS
    alpha: float = 0.2          # tasa de aprendizaje
    gamma: float = 0.9          # factor de descuento (peso de la consistencia futura)
    epsilon_start: float = 0.3
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.97

    prototype: np.ndarray = None       # feature promedio del rostro "self"
    max_dist: float = 1.0              # distancia usada para calibrar los bins
    q_table: np.ndarray = field(default=None)  # shape (n_bins*2, n_actions)

    def _init_q_table(self):
        # estado = bin_de_distancia * 2 + prev_action  -> n_bins*2 estados
        self.q_table = np.zeros((self.n_bins * 2, len(ACTIONS)), dtype=np.float32)

    def fit_prototype(self, self_features):
        feats = np.stack(self_features)
        proto = feats.mean(axis=0)
        norm = np.linalg.norm(proto)
        self.prototype = proto / norm if norm > 1e-6 else proto

    def distance(self, feat):
        """Distancia coseno (0 = identico, 2 = opuesto) al prototipo."""
        return 1.0 - float(np.dot(feat, self.prototype))

    def calibrate_max_dist(self, all_distances):
        self.max_dist = max(float(np.percentile(all_distances, MAX_DIST_CALIB_PCTL)), 1e-3)

    def bin_of(self, dist):
        d = min(max(dist, 0.0), self.max_dist)
        b = int((d / self.max_dist) * (self.n_bins - 1))
        return b

    def state_index(self, dist_bin, prev_action):
        return dist_bin * 2 + prev_action

    def policy_action(self, dist, prev_action, greedy=True, epsilon=0.0):
        s = self.state_index(self.bin_of(dist), prev_action)
        if (not greedy) and random.random() < epsilon:
            return random.choice(ACTIONS)
        return int(np.argmax(self.q_table[s]))

    def q_values(self, dist, prev_action):
        s = self.state_index(self.bin_of(dist), prev_action)
        return self.q_table[s].copy()

    # ---------------- entrenamiento ----------------

    def train(self, episodes_features, episodes_labels, n_epochs=200, verbose=True):
        """
        episodes_features: lista de vectores HOG (mezcla de self / others)
        episodes_labels:   lista paralela de labels (1 = self, 0 = others)
        Simula secuencias de video barajando los ejemplos y actualiza el Q-table
        con la regla estandar de Q-learning, incluyendo bonus de consistencia temporal.
        """
        if self.q_table is None:
            self._init_q_table()

        distances_all = [self.distance(f) for f in episodes_features]
        self.calibrate_max_dist(distances_all)

        n = len(episodes_features)
        epsilon = self.epsilon_start

        for epoch in range(n_epochs):
            order = list(range(n))
            random.shuffle(order)
            prev_action = ACTION_REJECT  # arranque neutro de cada "sesion" simulada

            for idx_pos, i in enumerate(order):
                feat = episodes_features[i]
                label = episodes_labels[i]
                dist = self.distance(feat)
                dbin = self.bin_of(dist)
                s = self.state_index(dbin, prev_action)

                # eleccion epsilon-greedy
                if random.random() < epsilon:
                    action = random.choice(ACTIONS)
                else:
                    action = int(np.argmax(self.q_table[s]))

                correct = (action == ACTION_ACCEPT and label == 1) or \
                          (action == ACTION_REJECT and label == 0)

                reward = 1.0 if correct else -1.0
                if action == prev_action:
                    reward += 0.2 if correct else -0.1

                # siguiente estado (siguiente ejemplo de la secuencia simulada)
                if idx_pos + 1 < len(order):
                    nxt = episodes_features[order[idx_pos + 1]]
                    ndist = self.distance(nxt)
                    ns = self.state_index(self.bin_of(ndist), action)
                    max_next_q = np.max(self.q_table[ns])
                else:
                    max_next_q = 0.0

                td_target = reward + self.gamma * max_next_q
                td_error = td_target - self.q_table[s, action]
                self.q_table[s, action] += self.alpha * td_error

                prev_action = action

            epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

            if verbose and (epoch + 1) % max(1, n_epochs // 10) == 0:
                acc = self._eval_accuracy(episodes_features, episodes_labels)
                print(f"  epoch {epoch + 1}/{n_epochs}  epsilon={epsilon:.3f}  "
                      f"accuracy_greedy={acc:.3f}")

    def _eval_accuracy(self, feats, labels):
        prev_action = ACTION_REJECT
        correct = 0
        for f, l in zip(feats, labels):
            d = self.distance(f)
            a = self.policy_action(d, prev_action, greedy=True)
            if (a == ACTION_ACCEPT and l == 1) or (a == ACTION_REJECT and l == 0):
                correct += 1
            prev_action = a
        return correct / len(labels)

    # ---------------- persistencia ----------------

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# 3. Utilidades de datos (captura y carga de imagenes)
# ---------------------------------------------------------------------------

def ensure_dirs():
    os.makedirs(os.path.join(DATA_DIR, "self"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "others"), exist_ok=True)


def load_features_from_dir(encoder, folder):
    feats = []
    if not os.path.isdir(folder):
        return feats
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        img = cv2.imread(path)
        if img is None:
            continue
        feat, box = encoder.encode_frame(img)
        if feat is not None:
            feats.append(feat)
        else:
            print(f"  [aviso] no se detecto rostro en {fname}, se omite")
    return feats


# ---------------------------------------------------------------------------
# 4. Comandos CLI
# ---------------------------------------------------------------------------

def cmd_capture(args):
    """Captura imagenes desde la camara y las guarda en data/<label>/."""
    ensure_dirs()
    out_dir = os.path.join(DATA_DIR, args.label)
    encoder = FaceEncoder()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la camara. Verifica permisos / indice de dispositivo.")
        return

    print(f"Capturando para '{args.label}'. Presiona 's' para guardar, 'q' para salir.")
    saved = 0
    existing = len(os.listdir(out_dir)) if os.path.isdir(out_dir) else 0

    while saved < args.n:
        ok, frame = cap.read()
        if not ok:
            break
        box = encoder.detect_largest_face(frame)
        disp = frame.copy()
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(disp, f"guardadas: {saved}/{args.n}  (s=guardar, q=salir)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Captura", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s') and box is not None:
            fname = os.path.join(out_dir, f"{args.label}_{existing + saved:04d}.jpg")
            cv2.imwrite(fname, frame)
            saved += 1
            print(f"  guardada {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Listo. {saved} imagenes guardadas en {out_dir}")


def cmd_train(args):
    ensure_dirs()
    encoder = FaceEncoder()

    print("Cargando imagenes 'self'...")
    self_feats = load_features_from_dir(encoder, os.path.join(DATA_DIR, "self"))
    print(f"  {len(self_feats)} rostros validos")

    print("Cargando imagenes 'others'...")
    other_feats = load_features_from_dir(encoder, os.path.join(DATA_DIR, "others"))
    print(f"  {len(other_feats)} rostros validos")

    if len(self_feats) < 5 or len(other_feats) < 5:
        print("Se necesitan al menos ~5 imagenes de 'self' y 5 de 'others'. "
              "Usa el comando 'capture' primero.")
        return

    agent = QLearningVerifier()
    agent.fit_prototype(self_feats)

    all_feats = self_feats + other_feats
    all_labels = [1] * len(self_feats) + [0] * len(other_feats)

    print("Entrenando agente Q-learning...")
    agent.train(all_feats, all_labels, n_epochs=args.epochs)

    agent.save(MODEL_PATH)
    print(f"Modelo guardado en {MODEL_PATH}")


def _draw_result(frame, box, accepted, dist, q_vals):
    x, y, w, h = box
    color = (0, 200, 0) if accepted else (0, 0, 220)
    label = "VOS" if accepted else "DESCONOCIDO"
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"{label}  dist={dist:.3f}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"Q(rechazar)={q_vals[0]:.2f}  Q(aceptar)={q_vals[1]:.2f}",
                (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def cmd_run_webcam(args):
    if not os.path.exists(MODEL_PATH):
        print("No hay modelo entrenado. Corre primero: python face_rl_recognizer.py train")
        return
    agent = QLearningVerifier.load(MODEL_PATH)
    encoder = FaceEncoder()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la camara.")
        return

    prev_action = ACTION_REJECT
    print("Ejecutando reconocimiento en vivo. Presiona 'q' para salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        feat, box = encoder.encode_frame(frame)
        if feat is not None:
            dist = agent.distance(feat)
            q_vals = agent.q_values(dist, prev_action)
            action = agent.policy_action(dist, prev_action, greedy=True)
            _draw_result(frame, box, action == ACTION_ACCEPT, dist, q_vals)
            prev_action = action
        else:
            cv2.putText(frame, "no se detecta rostro", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        cv2.imshow("Reconocimiento facial (RL)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def cmd_run_image(args):
    if not os.path.exists(MODEL_PATH):
        print("No hay modelo entrenado. Corre primero: python face_rl_recognizer.py train")
        return
    agent = QLearningVerifier.load(MODEL_PATH)
    encoder = FaceEncoder()

    img = cv2.imread(args.path)
    if img is None:
        print(f"No se pudo leer la imagen: {args.path}")
        return

    feat, box = encoder.encode_frame(img)
    if feat is None:
        print("No se detecto ningun rostro en la imagen.")
        return

    dist = agent.distance(feat)
    q_vals = agent.q_values(dist, ACTION_REJECT)
    action = agent.policy_action(dist, ACTION_REJECT, greedy=True)
    accepted = action == ACTION_ACCEPT

    _draw_result(img, box, accepted, dist, q_vals)
    out_path = os.path.splitext(args.path)[0] + "_resultado.jpg"
    cv2.imwrite(out_path, img)

    print(f"Resultado: {'VOS' if accepted else 'DESCONOCIDO'}  (distancia={dist:.3f})")
    print(f"Q-values -> rechazar={q_vals[0]:.3f}  aceptar={q_vals[1]:.3f}")
    print(f"Imagen anotada guardada en: {out_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Autoreconocimiento facial con Q-learning (RL)")
    sub = p.add_subparsers(dest="command", required=True)

    p_cap = sub.add_parser("capture", help="Capturar imagenes desde la camara")
    p_cap.add_argument("--label", choices=["self", "others"], required=True)
    p_cap.add_argument("--n", type=int, default=30, help="cantidad de imagenes a guardar")
    p_cap.set_defaults(func=cmd_capture)

    p_train = sub.add_parser("train", help="Entrenar el agente con las imagenes en data/")
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.set_defaults(func=cmd_train)

    p_web = sub.add_parser("run-webcam", help="Reconocimiento en vivo por camara")
    p_web.set_defaults(func=cmd_run_webcam)

    p_img = sub.add_parser("run-image", help="Reconocimiento sobre una imagen cargada")
    p_img.add_argument("--path", required=True)
    p_img.set_defaults(func=cmd_run_image)

    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
