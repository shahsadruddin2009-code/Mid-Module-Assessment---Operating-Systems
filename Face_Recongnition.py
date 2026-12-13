"""
================================================================================
MULTI-CLIENT BIOMETRIC FACE RECOGNITION, ML VERIFICATION & SECURITY DASHBOARD
Module: Face_Recongnition.py
Author: Shahzad Sadruddin (University ID: 2518306)
================================================================================

DETAILED ARCHITECTURAL NOTES:
-----------------------------
1. MULTI-CLIENT DATABASE & CRUD MANAGEMENT (SQLite + WAL + Secure Delete):
   - Supports any number of registered clients (not limited to Shahzad's photos).
   - Stores per-client identity records in `face_system.db` (`users` table):
       * Full Name (`name`)
       * Date of Birth (`dob`)
       * Identification Type (`id_type`: Government Issued ID or University ID)
       * Identification Number (`id_number` / `student_id`)
       * Role (`role`: OWNER_ADMIN, CLIENT, STUDENT, STAFF, etc.)
       * Encrypted Reference Portrait Path (`image_path`) & Image Folder (`images_dir`)
       * AES-256-GCM + Fernet Encrypted 128-D Biometric Embedding (`encrypted_encoding`)
       * OpenSSH Ed25519 Record Signature (`ssh_signature`)
   - Stores multiple enrolled face images per client in `client_images` table and
     managed per-client directories (`users/clients/client_<id>_<slug>/`).
   - Full CRUD operations available from both the Interactive CLI Menu and Live Web
     Dashboard: Add Client, Edit Client, Delete Client, View Clients, and Add Images
     (from `.jpg`, `.jpeg`, `.png`, `.heic`, `.mp4` files/folders or live webcam).

2. MACHINE LEARNING TRAINING & MULTI-PERSON VERIFICATION ENGINE:
   - Detection: OpenCV YuNet 5-landmark deep neural detector + CLAHE illumination
     normalization + Haar Cascade fallback.
   - Feature Extraction: OpenCV SFace 128-D L2-normalized facial embeddings with
     automatic Logitech C270 webcam optical/lighting augmentations.
   - Supervised ML Classifiers:
       a) Open-Set Verification Ensemble (`VotingClassifier`: RBF-SVM + MLP Neural
          Network + Random Forest) + `OneClassSVM` trained on all registered database
          clients vs. real & synthetic impostor embeddings so unknown strangers are
          strictly rejected (RED).
       b) Multi-Class Client Identification Ensemble (`VotingClassifier`: SVM + MLP +
          Random Forest) + Multi-Label `LBPHFaceRecognizer` + Per-Client 128-D Cosine
          Similarity matching to identify which exact database client is in view.

3. REAL-TIME CAMERA VERIFICATION & GREEN/RED DASHBOARD:
   - Live camera stream (Logitech C270 / V4L2 / DirectShow / simulation fallback)
     verifies every detected face against the ML-trained client database:
       * MATCHED CLIENT -> GREEN bounding box & GREEN dashboard status, showing the
         current camera face in GREEN alongside the matched person's stored database
         portrait in GREEN, plus their Name, Government/University ID#, and DOB.
       * UNKNOWN / UNREGISTERED -> RED bounding box & RED dashboard status ("ACCESS
         DENIED - NOT IN DATABASE"), logging the attempt and saving unknown snapshots.
   - Includes a built-in HTTP Live Web Dashboard (`http://127.0.0.1:8765`) with
     browser-based live view and interactive Add / Edit / Delete client controls.

4. CRYPTOGRAPHIC SECURITY & TAMPER-EVIDENT AUDIT TRAIL:
   - Biometric templates are encrypted at rest with AES-256-GCM wrapped in Fernet
     tokens derived via PBKDF2-HMAC-SHA256 (200,000 iterations) + SHA-256 integrity.
   - Client records, ML model registry entries, and blockchain-style HMAC-SHA256
     hash-chained access logs are digitally signed with an OpenSSH Ed25519 key pair.
================================================================================
"""

import base64
import hashlib
import hmac
import importlib
import json
import os
import platform
import queue
import secrets
import select
import shutil
import sqlite3
import stat
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
import numpy as np
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM

try:
    cv2 = importlib.import_module("cv2")
except ModuleNotFoundError as exc:
    if exc.name != "cv2":
        raise
    raise RuntimeError(
        "OpenCV is required. Install it with 'python -m pip install opencv-contrib-python' "
        "and select that Python interpreter in VS Code."
    ) from exc

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except Exception:
    HEIF_AVAILABLE = False

try:
    face_recognition = importlib.import_module("face_recognition")
    FACE_RECOGNITION_LIB_AVAILABLE = True
except Exception:
    face_recognition = None
    FACE_RECOGNITION_LIB_AVAILABLE = False

try:
    paramiko = importlib.import_module("paramiko")
    PARAMIKO_AVAILABLE = True
except Exception:
    paramiko = None
    PARAMIKO_AVAILABLE = False

try:
    bcrypt = importlib.import_module("bcrypt")
    BCRYPT_AVAILABLE = True
except Exception:
    bcrypt = None
    BCRYPT_AVAILABLE = False

try:
    GPIO = importlib.import_module("RPi.GPIO")
    GPIO_AVAILABLE = True
except Exception:
    GPIO = None
    GPIO_AVAILABLE = False


# ==========================================
# CONFIGURATION & PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_FILE = os.path.join(BASE_DIR, "face_system.db")
SHAHZAD_IMAGES_FOLDER = os.path.join(BASE_DIR, "Face_Recgnition_Images_Shahzad")
USERS_FOLDER = os.path.join(BASE_DIR, "users")
CLIENTS_IMAGES_ROOT = os.path.join(USERS_FOLDER, "clients")
UNKNOWN_FOLDER = os.path.join(BASE_DIR, "unknown_faces")
MODELS_FOLDER = os.path.join(BASE_DIR, "models")
SECURITY_FOLDER = os.path.join(BASE_DIR, ".security")

YUNET_MODEL_PATH = os.path.join(MODELS_FOLDER, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL_PATH = os.path.join(MODELS_FOLDER, "face_recognition_sface_2021dec.onnx")
HAAR_MODEL_PATH = os.path.join(MODELS_FOLDER, "haarcascade_frontalface_default.xml")
ML_MODEL_PATH = os.path.join(MODELS_FOLDER, "shahzad_face_ml_model.pkl")
LBPH_MODEL_PATH = os.path.join(MODELS_FOLDER, "lbph_shahzad_model.yml")
FEATURE_CACHE_PATH = os.path.join(MODELS_FOLDER, "feature_extraction_cache.pkl")
WEB_DASHBOARD_PORT = 8765

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
HAAR_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/"
    "haarcascades/haarcascade_frontalface_default.xml"
)

OWNER_NAME = "Shahzad Sadruddin"
OWNER_SHORT_NAME = "SHAHZAD"
OWNER_STUDENT_ID = "2518306"
OWNER_DEFAULT_DOB = "Not Set (Editable)"
OWNER_DEFAULT_ID_TYPE = "University ID"
CAMERA_MODEL_NAME = "Logitech C270 HD Webcam"

SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")
SUPPORTED_MEDIA_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif", ".mp4")

RELAY_PIN = 18
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
DASHBOARD_WIDTH = 1200
DASHBOARD_HEIGHT = 680

# Thresholds tuned for SFace 128-D embeddings + Scikit-Learn ML ensemble
COSINE_MATCH_THRESHOLD = 0.42
ML_PROBABILITY_THRESHOLD = 0.55
FACE_TOLERANCE = 0.50

frame_queue = queue.Queue(maxsize=5)
running = True
stop_event = threading.Event()
door_unlocked_until = 0.0

DASHBOARD_WINDOW_TITLE = "Multi-Client Face Recognition & ML Dashboard"
STOP_BTN_RECT = (1008, 13, 1182, 53)  # (x1, y1, x2, y2) clickable Stop button in OpenCV HUD


def request_stop(reason=""):
    """Signal all camera, recognition, and watcher threads to stop immediately."""
    global running
    was_running = running or (not stop_event.is_set())
    running = False
    stop_event.set()
    if reason and was_running:
        print(f"\n[Stop] {reason}")


def _close_all_opencv_windows():
    """Destroy all OpenCV windows on the main thread and pump Qt/X11 events so windows close cleanly."""
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        cv2.destroyAllWindows()
        for _ in range(6):
            cv2.waitKey(1)
    except Exception:
        pass

# In-memory decrypted biometric cache synced with SQLite `users` table
known_face_encodings = []
known_face_names = []
known_client_records = {}  # user_id (int) -> client metadata dict
_cached_portrait_by_uid = {}  # (user_id, w, h) -> resized BGR portrait


def ensure_directories():
    """Ensure all required runtime folders (including multi-client storage) exist."""
    for folder in (USERS_FOLDER, CLIENTS_IMAGES_ROOT, UNKNOWN_FOLDER, MODELS_FOLDER, SECURITY_FOLDER):
        os.makedirs(folder, exist_ok=True)


def ensure_vision_models():
    """Ensure OpenCV YuNet, SFace, and Haar Cascade model files exist locally."""
    ensure_directories()
    downloads = [
        (HAAR_MODEL_PATH, HAAR_URL, "Haar Cascade XML", 100_000),
        (YUNET_MODEL_PATH, YUNET_URL, "YuNet Face Detector ONNX", 150_000),
        (SFACE_MODEL_PATH, SFACE_URL, "SFace 128-D Face Recognizer ONNX", 30_000_000),
    ]
    for path, url, label, min_bytes in downloads:
        if not os.path.exists(path) or os.path.getsize(path) < min_bytes:
            print(f"[ML Setup] Downloading {label}...")
            urllib.request.urlretrieve(url, path)


# ==========================================
# SECURITY LAYER: SSH KEYS, AES-256-GCM, FERNET & HMAC
# ==========================================

class SecurityManager:
    """Manages OpenSSH Ed25519 keys, AES-256-GCM & Fernet encryption,
    PBKDF2/bcrypt password hashing, and HMAC-SHA256 tamper-evident audit chains."""

    def __init__(self, security_dir=SECURITY_FOLDER):
        self.security_dir = security_dir
        os.makedirs(self.security_dir, exist_ok=True)
        self.salt_file = os.path.join(self.security_dir, "master_salt.bin")
        self.secret_file = os.path.join(self.security_dir, "master_secret.key")
        self.ssh_priv_file = os.path.join(self.security_dir, "id_ed25519")
        self.ssh_pub_file = os.path.join(self.security_dir, "id_ed25519.pub")

        self._init_keys()

    def _restrict_permissions(self, filepath):
        try:
            os.chmod(filepath, stat.S_IRUSR | stat.S_IWUSR)
        except Exception:
            pass

    def _init_keys(self):
        if not os.path.exists(self.salt_file):
            with open(self.salt_file, "wb") as f:
                f.write(secrets.token_bytes(32))
            self._restrict_permissions(self.salt_file)

        if not os.path.exists(self.secret_file):
            with open(self.secret_file, "wb") as f:
                f.write(secrets.token_bytes(32))
            self._restrict_permissions(self.secret_file)

        with open(self.salt_file, "rb") as f:
            self.salt = f.read()
        with open(self.secret_file, "rb") as f:
            self.raw_secret = f.read()

        # Derive 256-bit key via PBKDF2-HMAC-SHA256 (200,000 iterations)
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=self.salt,
            iterations=200_000,
        )
        self.derived_key = kdf.derive(self.raw_secret)
        self.fernet = Fernet(base64.urlsafe_b64encode(self.derived_key))
        self.aesgcm = AESGCM(self.derived_key)
        self.hmac_key = hashlib.sha256(self.derived_key + b":hmac_audit").digest()

        # Initialize or load OpenSSH Ed25519 key pair for signing & SSH auth
        if not os.path.exists(self.ssh_priv_file) or not os.path.exists(self.ssh_pub_file):
            self._generate_ssh_keypair()
        else:
            self._load_ssh_keypair()

    def _generate_ssh_keypair(self):
        self.ssh_private_key = ed25519.Ed25519PrivateKey.generate()
        self.ssh_public_key = self.ssh_private_key.public_key()

        priv_bytes = self.ssh_private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.BestAvailableEncryption(self.derived_key),
        )
        pub_bytes = self.ssh_public_key.public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        pub_line = pub_bytes.decode("utf-8") + f" shahzad_{OWNER_STUDENT_ID}@raspberrypi\n"

        with open(self.ssh_priv_file, "wb") as f:
            f.write(priv_bytes)
        self._restrict_permissions(self.ssh_priv_file)

        with open(self.ssh_pub_file, "w", encoding="utf-8") as f:
            f.write(pub_line)

        self.ssh_public_openssh = pub_line.strip()
        self.ssh_fingerprint = self._compute_openssh_fingerprint(pub_bytes)

    def _load_ssh_keypair(self):
        with open(self.ssh_priv_file, "rb") as f:
            priv_bytes = f.read()
        self.ssh_private_key = serialization.load_ssh_private_key(
            priv_bytes, password=self.derived_key
        )
        self.ssh_public_key = self.ssh_private_key.public_key()
        with open(self.ssh_pub_file, "r", encoding="utf-8") as f:
            self.ssh_public_openssh = f.read().strip()
        pub_raw = self.ssh_public_key.public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        self.ssh_fingerprint = self._compute_openssh_fingerprint(pub_raw)

    @staticmethod
    def _compute_openssh_fingerprint(pub_openssh_bytes):
        parts = pub_openssh_bytes.split()
        raw_key = base64.b64decode(parts[1]) if len(parts) >= 2 else pub_openssh_bytes
        digest = hashlib.sha256(raw_key).digest()
        b64_fp = base64.b64encode(digest).decode("ascii").rstrip("=")
        return f"SHA256:{b64_fp}"

    def encrypt_biometric_vector(self, vector_np):
        """Encrypt a NumPy biometric embedding using AES-256-GCM + Fernet envelope."""
        raw_bytes = np.asarray(vector_np, dtype=np.float32).tobytes()
        nonce = secrets.token_bytes(12)
        aes_ct = self.aesgcm.encrypt(nonce, raw_bytes, associated_data=b"biometric_v1")
        envelope = base64.b64encode(nonce + aes_ct)
        fernet_token = self.fernet.encrypt(envelope).decode("utf-8")
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        return fernet_token, sha256_hex

    def decrypt_biometric_vector(self, fernet_token, expected_sha256=None):
        """Decrypt and verify integrity of an encrypted biometric embedding."""
        envelope = self.fernet.decrypt(fernet_token.encode("utf-8"))
        raw_payload = base64.b64decode(envelope)
        nonce, aes_ct = raw_payload[:12], raw_payload[12:]
        raw_bytes = self.aesgcm.decrypt(nonce, aes_ct, associated_data=b"biometric_v1")
        if expected_sha256:
            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if not hmac.compare_digest(actual_sha256, expected_sha256):
                raise ValueError("Biometric template SHA-256 integrity check failed!")
        return np.frombuffer(raw_bytes, dtype=np.float32).copy()

    def encrypt_text(self, plaintext):
        """Encrypt text metadata using Fernet (AES-128-CBC + HMAC-SHA256)."""
        return self.fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    def decrypt_text(self, token):
        return self.fernet.decrypt(token.encode("utf-8")).decode("utf-8")

    def sign_data_ssh(self, message_str):
        """Sign data using the OpenSSH Ed25519 private key."""
        sig = self.ssh_private_key.sign(message_str.encode("utf-8"))
        return base64.b64encode(sig).decode("ascii")

    def verify_ssh_signature(self, message_str, signature_b64):
        """Verify an OpenSSH Ed25519 signature."""
        try:
            sig = base64.b64decode(signature_b64.encode("ascii"))
            self.ssh_public_key.verify(sig, message_str.encode("utf-8"))
            return True
        except Exception:
            return False

    def compute_hmac_chain(self, prev_hash, payload_str):
        """Compute blockchain-style chained HMAC-SHA256 digest for audit logs."""
        msg = f"{prev_hash}|{payload_str}".encode("utf-8")
        return hmac.new(self.hmac_key, msg, hashlib.sha256).hexdigest()

    def hash_access_token(self, secret_pin):
        """Hash user security PIN/token using bcrypt (if available) or PBKDF2-SHA256."""
        if BCRYPT_AVAILABLE:
            return bcrypt.hashpw(secret_pin.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        dk = hashlib.pbkdf2_hmac("sha256", secret_pin.encode("utf-8"), self.salt, 200_000)
        return "pbkdf2_sha256$" + base64.b64encode(dk).decode("ascii")

    def get_ssh_tunnel_info(self, pi_host="shahzad-sadruddin.local", pi_user="shahsadruddin007", port=22):
        """Return SSH connection & Paramiko configuration for Raspberry Pi / Linux VM deployment."""
        import socket

        active_endpoint = f"{pi_user}@{pi_host}:{port} (offline/standby)"
        # 1. Check if shahzad-sadruddin.local resolves and is reachable on port 22
        candidates = [(pi_host, port, pi_user)]
        # 2. Check iPhone Hotspot subnet (172.20.10.2 .. 172.20.10.14)
        for last_octet in range(3, 15):
            candidates.append((f"172.20.10.{last_octet}", 22, pi_user))
        # 3. Check local QEMU Ubuntu VM (127.0.0.1:2222 from ~/.ssh/config)
        candidates.append(("127.0.0.1", 2222, "shahzad-sadruddin"))

        for host_ip, p, usr in candidates:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.15)
            try:
                if s.connect_ex((host_ip, p)) == 0:
                    active_endpoint = f"{usr}@{host_ip}:{p} [CONNECTED]"
                    break
            except Exception:
                pass
            finally:
                s.close()

        return {
            "ssh_library": "paramiko + cryptography OpenSSH Ed25519",
            "paramiko_ready": PARAMIKO_AVAILABLE,
            "target_host": active_endpoint,
            "hotspot_subnet": "172.20.10.2 - 172.20.10.14 (iPhone Personal Hotspot)",
            "private_key_path": self.ssh_priv_file,
            "public_key_path": self.ssh_pub_file,
            "fingerprint": self.ssh_fingerprint,
            "cipher_suite": "AES-256-GCM + Fernet (PBKDF2-HMAC-SHA256, 200k iter)",
        }


security_manager = None


def get_security_manager():
    global security_manager
    if security_manager is None:
        ensure_directories()
        security_manager = SecurityManager()
    return security_manager


# ==========================================
# ==========================================
# ENCRYPTED SQLITE DATABASE, MULTI-CLIENT CRUD & AUDIT CHAIN
# ==========================================
# Detailed Notes:
# - `users` stores every enrolled client's biographical info (Name, DOB,
#   Government Issued ID# or University ID#, Role), encrypted reference image
#   path, dedicated image folder, AES-256-GCM encrypted 128-D face centroid,
#   and OpenSSH Ed25519 digital signature.
# - `client_images` tracks multiple training photos associated with each client
#   (with foreign-key ON DELETE CASCADE cleanup).
# - `system_meta` tracks one-time initialization state so intentional deletions
#   of any client (including the default owner) persist across restarts.
# ==========================================

def _get_db_connection():
    ensure_directories()
    conn = sqlite3.connect(DATABASE_FILE, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA secure_delete=ON;")
    return conn


def _ensure_column(cursor, table_name, column_name, column_def):
    cursor.execute(f"PRAGMA table_info({table_name})")
    existing = {row[1] for row in cursor.fetchall()}
    if column_name not in existing:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")
        return True
    return False


def _slugify_name(name):
    """Create a filesystem-safe slug for a client's image folder."""
    cleaned = "".join(c if c.isalnum() else "_" for c in str(name).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_").lower() or "client"


def decrypt_path_safe(value):
    """Decrypt a Fernet-encrypted path stored in SQLite, falling back to plain string."""
    if not value:
        return ""
    sec = get_security_manager()
    try:
        return sec.decrypt_text(str(value))
    except Exception:
        return str(value)


def _build_user_ssh_payload(name, dob, id_type, id_number, role, enc_sha256, ssh_fp):
    """Canonical string signed by OpenSSH Ed25519 private key for tamper detection."""
    return f"{name}|{dob or ''}|{id_type or ''}|{id_number or ''}|{role or ''}|{enc_sha256 or 'NONE'}|{ssh_fp}"


def initialize_database():
    """Initialize SQLite database with multi-client CRUD schema, SSH keys,
    AES-256 encrypted biometrics, tamper-evident HMAC-SHA256 access logs, and ML registry."""
    ensure_directories()
    sec = get_security_manager()
    conn = _get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS system_meta(
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE,
        dob TEXT DEFAULT 'Not Specified',
        id_type TEXT DEFAULT 'University ID',
        id_number TEXT DEFAULT '',
        image_path TEXT,
        images_dir TEXT DEFAULT '',
        student_id TEXT DEFAULT '',
        role TEXT DEFAULT 'CLIENT',
        encrypted_encoding TEXT,
        encoding_sha256 TEXT,
        encryption_algo TEXT DEFAULT 'AES-256-GCM+Fernet-PBKDF2',
        access_token_hash TEXT,
        ssh_key_fingerprint TEXT,
        ssh_signature TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Backward-compatible schema migration for existing databases
    migrated_cols = False
    for col, col_def in [
        ("dob", "TEXT DEFAULT 'Not Specified'"),
        ("id_type", "TEXT DEFAULT 'University ID'"),
        ("id_number", "TEXT DEFAULT ''"),
        ("images_dir", "TEXT DEFAULT ''"),
        ("student_id", "TEXT DEFAULT ''"),
        ("role", "TEXT DEFAULT 'CLIENT'"),
        ("encrypted_encoding", "TEXT"),
        ("encoding_sha256", "TEXT"),
        ("encryption_algo", "TEXT DEFAULT 'AES-256-GCM+Fernet-PBKDF2'"),
        ("access_token_hash", "TEXT"),
        ("ssh_key_fingerprint", "TEXT"),
        ("ssh_signature", "TEXT"),
        ("created_at", "TIMESTAMP"),
        ("updated_at", "TIMESTAMP"),
    ]:
        if _ensure_column(cursor, "users", col, col_def):
            migrated_cols = True

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS client_images(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        file_path TEXT NOT NULL,
        encrypted_encoding TEXT,
        encoding_sha256 TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS access_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_name TEXT,
        access_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        status TEXT,
        confidence REAL DEFAULT 0.0,
        camera_device TEXT DEFAULT 'Logitech C270 HD Webcam',
        encrypted_details TEXT,
        prev_log_hash TEXT,
        hmac_signature TEXT,
        ssh_signature TEXT
    )
    """)

    for col, col_def in [
        ("confidence", "REAL DEFAULT 0.0"),
        ("camera_device", "TEXT DEFAULT 'Logitech C270 HD Webcam'"),
        ("encrypted_details", "TEXT"),
        ("prev_log_hash", "TEXT"),
        ("hmac_signature", "TEXT"),
        ("ssh_signature", "TEXT"),
    ]:
        _ensure_column(cursor, "access_log", col, col_def)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS security_ssh_keys(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        key_name TEXT UNIQUE,
        key_type TEXT,
        public_key_openssh TEXT,
        fingerprint_sha256 TEXT,
        cipher_suite TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        status TEXT DEFAULT 'ACTIVE'
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ml_models_registry(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT,
        owner_name TEXT,
        positive_samples INTEGER,
        negative_samples INTEGER,
        train_accuracy REAL,
        cv_accuracy REAL,
        model_path TEXT,
        model_sha256 TEXT,
        ssh_signature TEXT,
        trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Register active OpenSSH Ed25519 key in security_ssh_keys
    cursor.execute(
        """
        INSERT OR REPLACE INTO security_ssh_keys
        (key_name, key_type, public_key_openssh, fingerprint_sha256, cipher_suite, status)
        VALUES (?, ?, ?, ?, ?, 'ACTIVE')
        """,
        (
            f"rpi_face_auth_{OWNER_STUDENT_ID}",
            "ssh-ed25519 (OpenSSH)",
            sec.ssh_public_openssh,
            sec.ssh_fingerprint,
            "AES-256-GCM + Fernet + PBKDF2-SHA256",
        ),
    )

    # Migrate existing user rows so id_number, id_type, dob, images_dir, and SSH signatures are populated
    cursor.execute(
        "SELECT id, name, dob, id_type, id_number, student_id, role, images_dir, encoding_sha256 FROM users"
    )
    existing_users = cursor.fetchall()
    for uid, uname, dob, id_type, id_num, stu_id, role, img_dir, sha_hex in existing_users:
        new_id_num = (id_num or "").strip() or (stu_id or "").strip() or OWNER_STUDENT_ID
        new_id_type = (id_type or "").strip() or OWNER_DEFAULT_ID_TYPE
        new_dob = (dob or "").strip() or OWNER_DEFAULT_DOB
        new_img_dir = (img_dir or "").strip()
        if not new_img_dir:
            if uname == OWNER_NAME and os.path.exists(SHAHZAD_IMAGES_FOLDER):
                new_img_dir = SHAHZAD_IMAGES_FOLDER
            else:
                new_img_dir = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{uid}_{_slugify_name(uname)}")
                os.makedirs(new_img_dir, exist_ok=True)
        if migrated_cols or not id_num or not img_dir:
            payload = _build_user_ssh_payload(
                uname, new_dob, new_id_type, new_id_num, role or "CLIENT", sha_hex, sec.ssh_fingerprint
            )
            new_sig = sec.sign_data_ssh(payload)
            cursor.execute(
                """
                UPDATE users
                SET dob = ?, id_type = ?, id_number = ?, student_id = ?, images_dir = ?,
                    ssh_key_fingerprint = ?, ssh_signature = ?
                WHERE id = ?
                """,
                (new_dob, new_id_type, new_id_num, new_id_num, new_img_dir, sec.ssh_fingerprint, new_sig, uid),
            )

    # Seed default owner record ONLY once on initial setup (never resurrect if intentionally deleted later)
    cursor.execute("SELECT value FROM system_meta WHERE key = 'default_owner_seeded'")
    seeded_row = cursor.fetchone()
    if not seeded_row:
        if len(existing_users) == 0 and os.path.exists(SHAHZAD_IMAGES_FOLDER):
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            default_portrait = os.path.join(USERS_FOLDER, "Shahzad_Sadruddin.jpg")
            enc_path = sec.encrypt_text(default_portrait)
            token_hash = sec.hash_access_token(f"{OWNER_NAME}:{OWNER_STUDENT_ID}:RPi_Auth")
            payload = _build_user_ssh_payload(
                OWNER_NAME,
                OWNER_DEFAULT_DOB,
                OWNER_DEFAULT_ID_TYPE,
                OWNER_STUDENT_ID,
                "OWNER_ADMIN",
                None,
                sec.ssh_fingerprint,
            )
            ssh_sig = sec.sign_data_ssh(payload)
            cursor.execute(
                """
                INSERT INTO users(
                    name, dob, id_type, id_number, image_path, images_dir, student_id,
                    role, encryption_algo, access_token_hash, ssh_key_fingerprint,
                    ssh_signature, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    OWNER_NAME,
                    OWNER_DEFAULT_DOB,
                    OWNER_DEFAULT_ID_TYPE,
                    OWNER_STUDENT_ID,
                    enc_path,
                    SHAHZAD_IMAGES_FOLDER,
                    OWNER_STUDENT_ID,
                    "OWNER_ADMIN",
                    "AES-256-GCM+Fernet-PBKDF2",
                    token_hash,
                    sec.ssh_fingerprint,
                    ssh_sig,
                    now_str,
                    now_str,
                ),
            )
        cursor.execute(
            "INSERT OR REPLACE INTO system_meta(key, value) VALUES ('default_owner_seeded', '1')"
        )

    conn.commit()
    conn.close()


def insert_user(
    name,
    image_path,
    encoding_vector=None,
    student_id=OWNER_STUDENT_ID,
    role="CLIENT",
    dob=None,
    id_type=None,
    id_number=None,
    images_dir=None,
):
    """Insert or update a client record with AES-256-GCM encrypted biometric vector and SSH signature."""
    initialize_database()
    sec = get_security_manager()
    enc_token = None
    enc_sha256 = None
    if encoding_vector is not None:
        enc_token, enc_sha256 = sec.encrypt_biometric_vector(encoding_vector)

    effective_id_num = (id_number if id_number is not None else student_id) or ""
    effective_id_type = id_type or "University ID"
    effective_dob = dob or "Not Specified"
    enc_path = sec.encrypt_text(str(image_path)) if image_path else ""
    token_hash = sec.hash_access_token(f"{name}:{effective_id_num}:RPi_Auth")
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, dob, id_type, id_number, role, image_path, images_dir, encrypted_encoding, encoding_sha256 FROM users WHERE name = ?",
        (name,),
    )
    existing = cursor.fetchone()

    if existing:
        uid, ex_dob, ex_id_type, ex_id_num, ex_role, ex_img_path, ex_img_dir, ex_enc, ex_sha = existing
        final_dob = dob if dob is not None else (ex_dob or "Not Specified")
        final_id_type = id_type if id_type is not None else (ex_id_type or "University ID")
        final_id_num = id_number if id_number is not None else (ex_id_num or effective_id_num)
        final_role = role if role is not None else (ex_role or "CLIENT")
        final_enc_path = enc_path if image_path else ex_img_path
        final_img_dir = images_dir if images_dir is not None else ex_img_dir
        final_enc_vec = enc_token if enc_token is not None else ex_enc
        final_sha = enc_sha256 if enc_sha256 is not None else ex_sha
        payload_to_sign = _build_user_ssh_payload(
            name, final_dob, final_id_type, final_id_num, final_role, final_sha, sec.ssh_fingerprint
        )
        ssh_sig = sec.sign_data_ssh(payload_to_sign)
        cursor.execute(
            """
            UPDATE users
            SET dob = ?, id_type = ?, id_number = ?, student_id = ?, role = ?,
                image_path = ?, images_dir = ?, encrypted_encoding = ?, encoding_sha256 = ?,
                encryption_algo = ?, access_token_hash = ?, ssh_key_fingerprint = ?,
                ssh_signature = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                final_dob,
                final_id_type,
                final_id_num,
                final_id_num,
                final_role,
                final_enc_path,
                final_img_dir,
                final_enc_vec,
                final_sha,
                "AES-256-GCM+Fernet-PBKDF2",
                token_hash,
                sec.ssh_fingerprint,
                ssh_sig,
                now_str,
                uid,
            ),
        )
        user_id = uid
    else:
        payload_to_sign = _build_user_ssh_payload(
            name, effective_dob, effective_id_type, effective_id_num, role, enc_sha256, sec.ssh_fingerprint
        )
        ssh_sig = sec.sign_data_ssh(payload_to_sign)
        cursor.execute(
            """
            INSERT INTO users(
                name, dob, id_type, id_number, image_path, images_dir, student_id, role,
                encrypted_encoding, encoding_sha256, encryption_algo, access_token_hash,
                ssh_key_fingerprint, ssh_signature, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                effective_dob,
                effective_id_type,
                effective_id_num,
                enc_path,
                images_dir or "",
                effective_id_num,
                role,
                enc_token,
                enc_sha256,
                "AES-256-GCM+Fernet-PBKDF2",
                token_hash,
                sec.ssh_fingerprint,
                ssh_sig,
                now_str,
                now_str,
            ),
        )
        user_id = cursor.lastrowid
        if not images_dir:
            auto_dir = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{user_id}_{_slugify_name(name)}")
            os.makedirs(auto_dir, exist_ok=True)
            cursor.execute("UPDATE users SET images_dir = ? WHERE id = ?", (auto_dir, user_id))

    conn.commit()
    conn.close()
    return user_id


def _count_client_media_files(user_id, images_dir, db_img_count):
    """Count total media files available for a client across their directory and `client_images`."""
    files_found = set()
    if images_dir and os.path.isdir(images_dir):
        for fname in os.listdir(images_dir):
            if fname.startswith("_portrait_thumb"):
                continue
            if fname.lower().endswith(SUPPORTED_MEDIA_EXTS):
                files_found.add(os.path.abspath(os.path.join(images_dir, fname)))
    return max(len(files_found), int(db_img_count or 0))


def get_all_clients():
    """Return all registered client records from `face_system.db` as a list of dicts."""
    initialize_database()
    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT u.id, u.name, u.dob, u.id_type, u.id_number, u.student_id, u.role,
               u.image_path, u.images_dir, u.encrypted_encoding, u.encoding_sha256,
               u.created_at, u.updated_at,
               (SELECT COUNT(*) FROM client_images ci WHERE ci.user_id = u.id) AS db_img_cnt
        FROM users u
        ORDER BY u.id ASC
        """
    )
    rows = cursor.fetchall()
    conn.close()

    clients = []
    for (
        uid, name, dob, id_type, id_num, stu_id, role,
        enc_img_path, imgs_dir, enc_vec, sha_hex, created_at, updated_at, db_img_cnt
    ) in rows:
        portrait_path = decrypt_path_safe(enc_img_path)
        effective_id = (id_num or "").strip() or (stu_id or "").strip() or "N/A"
        clients.append({
            "id": uid,
            "name": name,
            "dob": (dob or "Not Specified").strip(),
            "id_type": (id_type or "University ID").strip(),
            "id_number": effective_id,
            "role": (role or "CLIENT").strip(),
            "portrait_path": portrait_path,
            "images_dir": imgs_dir or "",
            "has_biometrics": bool(enc_vec and sha_hex),
            "image_count": _count_client_media_files(uid, imgs_dir, db_img_cnt),
            "created_at": created_at,
            "updated_at": updated_at,
        })
    return clients


def get_client_by_id(user_id):
    """Fetch a single client record dictionary by numeric database ID."""
    for client in get_all_clients():
        if client["id"] == int(user_id):
            return client
    return None


def _crop_portrait_thumbnail(bgr_img, face_row=None):
    """Create a well-framed ID-card portrait crop around a detected face."""
    if bgr_img is None or bgr_img.size == 0:
        return bgr_img
    ph, pw = bgr_img.shape[:2]
    if face_row is not None:
        fx, fy, fw, fh = [int(v) for v in face_row[:4]]
        cx, cy = fx + fw // 2, fy + fh // 2
        half_w = max(80, int(fw * 0.95))
        half_h = max(95, int(fh * 1.15))
        x1, y1 = max(0, cx - half_w), max(0, cy - int(half_h * 0.95))
        x2, y2 = min(pw, cx + half_w), min(ph, cy + int(half_h * 1.10))
        if x2 > x1 + 20 and y2 > y1 + 20:
            return bgr_img[y1:y2, x1:x2].copy()
    return bgr_img.copy()


def _expand_media_sources(image_sources):
    """Expand a file path, list of paths, or directory path into concrete media file paths."""
    if not image_sources:
        return []
    if isinstance(image_sources, (str, bytes)):
        raw_items = [image_sources]
    else:
        raw_items = list(image_sources)

    resolved = []
    for item in raw_items:
        if not item:
            continue
        p = os.path.expanduser(str(item).strip().strip('"').strip("'"))
        if not p:
            continue
        if os.path.isdir(p):
            for fname in sorted(os.listdir(p)):
                if fname.lower().endswith(SUPPORTED_MEDIA_EXTS) and not fname.startswith("_portrait_thumb"):
                    resolved.append(os.path.abspath(os.path.join(p, fname)))
        elif os.path.isfile(p) and p.lower().endswith(SUPPORTED_MEDIA_EXTS):
            resolved.append(os.path.abspath(p))
    return resolved


def add_images_to_client(user_id, image_sources, replace_existing=False, auto_train=True):
    """Enroll one or more images/videos (or numpy BGR frames) for a database client,
    encrypt extracted 128-D face templates, generate their ID portrait, and re-train ML."""
    global _cached_portrait_by_uid
    initialize_database()
    client = get_client_by_id(user_id)
    if client is None:
        raise ValueError(f"Client ID {user_id} does not exist in database.")

    sec = get_security_manager()
    engine = get_vision_engine()

    # Determine dedicated writable storage folder for this client's managed images
    client_dir = client["images_dir"]
    if not client_dir or os.path.abspath(client_dir) == os.path.abspath(SHAHZAD_IMAGES_FOLDER):
        # Keep Shahzad's original dataset untouched; place newly added CRUD images in a managed folder
        # ONLY if replace_existing is requested, otherwise store extra images in client's subfolder
        if replace_existing:
            client_dir = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{client['id']}_{_slugify_name(client['name'])}")
        elif not client_dir:
            client_dir = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{client['id']}_{_slugify_name(client['name'])}")

    managed_client_dir = (
        client_dir
        if os.path.abspath(client_dir) != os.path.abspath(SHAHZAD_IMAGES_FOLDER)
        else os.path.join(CLIENTS_IMAGES_ROOT, f"client_{client['id']}_{_slugify_name(client['name'])}")
    )
    os.makedirs(managed_client_dir, exist_ok=True)

    conn = _get_db_connection()
    cursor = conn.cursor()

    if replace_existing:
        cursor.execute("SELECT file_path FROM client_images WHERE user_id = ?", (client["id"],))
        for (old_fp,) in cursor.fetchall():
            old_dec = decrypt_path_safe(old_fp)
            if old_dec and os.path.isfile(old_dec) and os.path.abspath(managed_client_dir) in os.path.abspath(old_dec):
                try:
                    os.remove(old_dec)
                except OSError:
                    pass
        cursor.execute("DELETE FROM client_images WHERE user_id = ?", (client["id"],))
        if os.path.isdir(managed_client_dir):
            for fn in os.listdir(managed_client_dir):
                try:
                    os.remove(os.path.join(managed_client_dir, fn))
                except OSError:
                    pass
        cursor.execute("UPDATE users SET images_dir = ? WHERE id = ?", (managed_client_dir, client["id"]))

    added_count = 0
    skipped_no_face = 0
    portrait_saved_path = None
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Support passing either file/directory paths OR in-memory numpy BGR frames (e.g. from webcam/web upload)
    bgr_frames_to_enroll = []
    if isinstance(image_sources, list) and image_sources and isinstance(image_sources[0], np.ndarray):
        for idx, frame_bgr in enumerate(image_sources):
            bgr_frames_to_enroll.append((f"capture_{ts_tag}_{idx + 1:02d}.jpg", frame_bgr))
    else:
        file_list = _expand_media_sources(image_sources)
        for idx, src_path in enumerate(file_list):
            if src_path.lower().endswith(".mp4"):
                cap = cv2.VideoCapture(src_path)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for s_i, f_pos in enumerate([max(0, total // 3), max(0, (2 * total) // 3)]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_pos)
                    ret, frm = cap.read()
                    if ret and frm is not None:
                        bgr_frames_to_enroll.append((f"vid_{ts_tag}_{idx + 1}_{s_i + 1}.jpg", frm))
                cap.release()
            else:
                bgr = load_image_any_format(src_path)
                if bgr is not None:
                    stem = _slugify_name(os.path.splitext(os.path.basename(src_path))[0])[:24]
                    bgr_frames_to_enroll.append((f"img_{ts_tag}_{idx + 1:02d}_{stem}.jpg", bgr))

    for out_name, bgr in bgr_frames_to_enroll:
        faces = engine.detect_faces(bgr)
        if not faces:
            skipped_no_face += 1
            continue
        # Select primary (largest area) detected face in the image
        primary_face = max(faces, key=lambda r: float(r[2]) * float(r[3]))
        feat, _, _ = engine.extract_embedding_and_crop(bgr, primary_face)

        dest_path = os.path.join(managed_client_dir, out_name)
        cv2.imwrite(dest_path, bgr)
        enc_vec, sha_hex = sec.encrypt_biometric_vector(feat)
        enc_fp = sec.encrypt_text(dest_path)
        cursor.execute(
            """
            INSERT INTO client_images(user_id, file_path, encrypted_encoding, encoding_sha256)
            VALUES (?, ?, ?, ?)
            """,
            (client["id"], enc_fp, enc_vec, sha_hex),
        )
        added_count += 1

        if portrait_saved_path is None:
            thumb_bgr = _crop_portrait_thumbnail(bgr, primary_face)
            portrait_saved_path = os.path.join(managed_client_dir, "_portrait_thumb.jpg")
            cv2.imwrite(portrait_saved_path, thumb_bgr)

    # Update client's primary portrait if not already set (or if replaced)
    existing_portrait = client["portrait_path"]
    if portrait_saved_path and (replace_existing or not existing_portrait or not os.path.exists(existing_portrait)):
        cursor.execute(
            "UPDATE users SET image_path = ?, updated_at = ? WHERE id = ?",
            (
                sec.encrypt_text(portrait_saved_path),
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                client["id"],
            ),
        )

    conn.commit()
    conn.close()

    _cached_portrait_by_uid.pop(client["id"], None)

    if auto_train and (added_count > 0 or replace_existing):
        train_ml_model()

    return {"added": added_count, "skipped_no_face": skipped_no_face, "client_id": client["id"]}


def add_client_record(
    name,
    dob="Not Specified",
    id_type="Government Issued ID",
    id_number="",
    image_sources=None,
    role="CLIENT",
    auto_train=True,
):
    """Create a new client in the encrypted SQLite database, enroll their face images,
    and re-train the multi-client ML verification models."""
    initialize_database()
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Client name cannot be empty.")

    clean_dob = str(dob or "Not Specified").strip() or "Not Specified"
    clean_id_type = str(id_type or "Government Issued ID").strip() or "Government Issued ID"
    clean_id_num = str(id_number or "").strip() or "PENDING"
    clean_role = str(role or "CLIENT").strip() or "CLIENT"

    conn = _get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id FROM users WHERE LOWER(name) = LOWER(?)", (clean_name,))
    if cur.fetchone():
        conn.close()
        raise ValueError(f"A client named '{clean_name}' already exists. Use Edit Client to update their record.")
    conn.close()

    uid = insert_user(
        name=clean_name,
        image_path="",
        encoding_vector=None,
        student_id=clean_id_num,
        role=clean_role,
        dob=clean_dob,
        id_type=clean_id_type,
        id_number=clean_id_num,
    )

    enroll_summary = {"added": 0, "skipped_no_face": 0}
    if image_sources:
        enroll_summary = add_images_to_client(uid, image_sources, replace_existing=False, auto_train=False)

    if auto_train:
        train_ml_model()

    log_access(f"ADMIN:ADDED:{clean_name}", "ENROLLED", confidence=1.0)
    return {"client": get_client_by_id(uid), "enrollment": enroll_summary}


def edit_client_record(
    user_id,
    name=None,
    dob=None,
    id_type=None,
    id_number=None,
    role=None,
    new_image_sources=None,
    replace_images=False,
    auto_train=True,
):
    """Update an existing client's biographical metadata and/or enrolled face images,
    re-sign the encrypted SQLite record with OpenSSH Ed25519, and re-train ML."""
    global _cached_portrait_by_uid
    initialize_database()
    client = get_client_by_id(user_id)
    if client is None:
        raise ValueError(f"Client ID {user_id} not found.")

    sec = get_security_manager()
    conn = _get_db_connection()
    cursor = conn.cursor()

    updated_name = str(name).strip() if (name is not None and str(name).strip()) else client["name"]
    updated_dob = str(dob).strip() if (dob is not None and str(dob).strip()) else client["dob"]
    updated_id_type = str(id_type).strip() if (id_type is not None and str(id_type).strip()) else client["id_type"]
    updated_id_num = str(id_number).strip() if (id_number is not None and str(id_number).strip()) else client["id_number"]
    updated_role = str(role).strip() if (role is not None and str(role).strip()) else client["role"]

    if updated_name.lower() != client["name"].lower():
        cursor.execute("SELECT id FROM users WHERE LOWER(name) = LOWER(?) AND id != ?", (updated_name, client["id"]))
        if cursor.fetchone():
            conn.close()
            raise ValueError(f"Another client named '{updated_name}' already exists.")

    cursor.execute("SELECT encoding_sha256 FROM users WHERE id = ?", (client["id"],))
    row = cursor.fetchone()
    sha_hex = row[0] if row else None

    token_hash = sec.hash_access_token(f"{updated_name}:{updated_id_num}:RPi_Auth")
    payload = _build_user_ssh_payload(
        updated_name, updated_dob, updated_id_type, updated_id_num, updated_role, sha_hex, sec.ssh_fingerprint
    )
    ssh_sig = sec.sign_data_ssh(payload)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        """
        UPDATE users
        SET name = ?, dob = ?, id_type = ?, id_number = ?, student_id = ?, role = ?,
            access_token_hash = ?, ssh_key_fingerprint = ?, ssh_signature = ?, updated_at = ?
        WHERE id = ?
        """,
        (
            updated_name,
            updated_dob,
            updated_id_type,
            updated_id_num,
            updated_id_num,
            updated_role,
            token_hash,
            sec.ssh_fingerprint,
            ssh_sig,
            now_str,
            client["id"],
        ),
    )
    conn.commit()
    conn.close()

    _cached_portrait_by_uid.pop(client["id"], None)

    enroll_summary = {"added": 0, "skipped_no_face": 0}
    if new_image_sources is not None:
        enroll_summary = add_images_to_client(
            client["id"], new_image_sources, replace_existing=replace_images, auto_train=False
        )
    elif replace_images:
        add_images_to_client(client["id"], [], replace_existing=True, auto_train=False)

    if auto_train:
        train_ml_model()
    else:
        load_registered_users(auto_train=False)

    log_access(f"ADMIN:EDITED:{updated_name}", "UPDATED", confidence=1.0)
    return {"client": get_client_by_id(client["id"]), "enrollment": enroll_summary}


def delete_client_record(user_id, remove_files=True, auto_train=True):
    """Delete a client record and their encrypted biometric templates from SQLite,
    clean up managed client images, and re-train the ML model."""
    global _cached_portrait_by_uid
    initialize_database()
    client = get_client_by_id(user_id)
    if client is None:
        raise ValueError(f"Client ID {user_id} not found.")

    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT file_path FROM client_images WHERE user_id = ?", (client["id"],))
    img_rows = cursor.fetchall()
    cursor.execute("DELETE FROM client_images WHERE user_id = ?", (client["id"],))
    cursor.execute("DELETE FROM users WHERE id = ?", (client["id"],))
    conn.commit()
    conn.close()

    _cached_portrait_by_uid.pop(client["id"], None)

    if remove_files:
        # Never delete the workspace's original Face_Recgnition_Images_Shahzad dataset folder;
        # only delete managed folders inside users/clients/
        for (enc_fp,) in img_rows:
            fp = decrypt_path_safe(enc_fp)
            if fp and os.path.isfile(fp) and os.path.abspath(CLIENTS_IMAGES_ROOT) in os.path.abspath(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass
        managed_dir = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{client['id']}_{_slugify_name(client['name'])}")
        for candidate_dir in (client["images_dir"], managed_dir):
            if (
                candidate_dir
                and os.path.isdir(candidate_dir)
                and os.path.abspath(CLIENTS_IMAGES_ROOT) in os.path.abspath(candidate_dir)
            ):
                shutil.rmtree(candidate_dir, ignore_errors=True)

    if auto_train:
        train_ml_model()
    else:
        load_registered_users(auto_train=False)

    log_access(f"ADMIN:DELETED:{client['name']}", "REMOVED", confidence=0.0)
    return client


def log_access(name, status, confidence=0.0, camera_device=CAMERA_MODEL_NAME):
    """Record an access event with encrypted metadata, chained HMAC-SHA256, and SSH signature."""
    sec = get_security_manager()
    conn = _get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT hmac_signature FROM access_log ORDER BY id DESC LIMIT 1")
    row = cursor.fetchone()
    prev_hash = row[0] if (row and row[0]) else ("0" * 64)

    ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    details_json = json.dumps({
        "user": name,
        "status": status,
        "confidence": round(float(confidence), 4),
        "camera": camera_device,
        "host": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "ssh_fp": sec.ssh_fingerprint,
        "timestamp_utc": ts_str,
    })
    encrypted_details = sec.encrypt_text(details_json)
    chain_payload = f"{name}|{ts_str}|{status}|{confidence:.4f}|{camera_device}"
    hmac_sig = sec.compute_hmac_chain(prev_hash, chain_payload)
    ssh_sig = sec.sign_data_ssh(f"{prev_hash}|{hmac_sig}|{chain_payload}")

    cursor.execute(
        """
        INSERT INTO access_log(
            user_name, access_time, status, confidence, camera_device,
            encrypted_details, prev_log_hash, hmac_signature, ssh_signature
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            name,
            ts_str,
            status,
            round(float(confidence), 4),
            camera_device,
            encrypted_details,
            prev_hash,
            hmac_sig,
            ssh_sig,
        ),
    )
    conn.commit()
    conn.close()


def get_recent_access_logs(limit=5):
    """Fetch recent access log rows for display on the dashboard."""
    if not os.path.exists(DATABASE_FILE):
        return []
    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT user_name, access_time, status, confidence
        FROM access_log
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def verify_database_security():
    """Verify SSH signatures, AES-256-GCM biometric encryption, and HMAC-SHA256 log chain
    across all registered clients in `face_system.db`."""
    initialize_database()
    sec = get_security_manager()
    conn = _get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id, name, dob, id_type, id_number, student_id, role,
               encrypted_encoding, encoding_sha256, ssh_key_fingerprint, ssh_signature
        FROM users
        ORDER BY id ASC
        """
    )
    users = cursor.fetchall()
    user_results = []
    for uid, name, dob, id_type, id_num, student_id, role, enc_vec, sha_hex, fp, ssh_sig in users:
        vec_ok = False
        vec_dim = 0
        if enc_vec and sha_hex:
            try:
                vec = sec.decrypt_biometric_vector(enc_vec, expected_sha256=sha_hex)
                vec_ok = True
                vec_dim = len(vec)
            except Exception:
                vec_ok = False
        effective_id = id_num or student_id or ""
        payload_new = _build_user_ssh_payload(name, dob, id_type, effective_id, role, sha_hex, fp)
        payload_legacy = f"{name}|{student_id}|{role}|{sha_hex or 'NONE'}|{fp}"
        sig_ok = False
        if ssh_sig:
            sig_ok = sec.verify_ssh_signature(payload_new, ssh_sig) or sec.verify_ssh_signature(payload_legacy, ssh_sig)
        user_results.append({
            "id": uid,
            "name": name,
            "dob": dob or "Not Specified",
            "id_type": id_type or "University ID",
            "id_number": effective_id,
            "student_id": effective_id,
            "role": role or "CLIENT",
            "biometric_aes256_decrypted": vec_ok,
            "embedding_dim": vec_dim,
            "ssh_signature_valid": sig_ok,
            "ssh_fingerprint": fp,
        })

    cursor.execute(
        "SELECT user_name, access_time, status, confidence, camera_device, prev_log_hash, hmac_signature, ssh_signature FROM access_log ORDER BY id ASC"
    )
    logs = cursor.fetchall()
    conn.close()

    chain_valid = True
    verified_logs = 0
    expected_prev = "0" * 64
    for uname, ts, status, conf, cam, prev_h, hmac_sig, ssh_sig in logs:
        if not hmac_sig or not ssh_sig:
            continue
        conf_val = float(conf or 0.0)
        chain_payload = f"{uname}|{ts}|{status}|{conf_val:.4f}|{cam}"
        expected_hmac = sec.compute_hmac_chain(prev_h, chain_payload)
        sig_ok = sec.verify_ssh_signature(f"{prev_h}|{hmac_sig}|{chain_payload}", ssh_sig)
        if prev_h != expected_prev or not hmac.compare_digest(expected_hmac, hmac_sig) or not sig_ok:
            chain_valid = False
        else:
            verified_logs += 1
        expected_prev = hmac_sig

    report = {
        "database_file": DATABASE_FILE,
        "ssh_public_key": sec.ssh_public_openssh,
        "ssh_fingerprint": sec.ssh_fingerprint,
        "encryption_cipher": "AES-256-GCM + Fernet (PBKDF2-HMAC-SHA256, 200,000 iterations)",
        "ssh_tunnel_info": sec.get_ssh_tunnel_info(),
        "users_verified": user_results,
        "audit_log_entries_verified": verified_logs,
        "hmac_chain_intact": chain_valid,
    }
    return report


def print_security_audit_report():
    """Print a detailed summary of multi-client database encryption, SSH keys, and audit logs."""
    report = verify_database_security()
    print("\n" + "=" * 78)
    print("  MULTI-CLIENT DATABASE & SSH SECURITY VERIFICATION REPORT")
    print("=" * 78)
    print(f"  Database File       : {report['database_file']}")
    print(f"  Encryption Suite    : {report['encryption_cipher']}")
    print(f"  SSH Key Fingerprint : {report['ssh_fingerprint']}")
    print(f"  SSH Public Key      : {report['ssh_public_key'][:68]}...")
    print(f"  SSH / Paramiko Ready: {report['ssh_tunnel_info']['paramiko_ready']} "
          f"(Target: {report['ssh_tunnel_info']['target_host']})")
    print(f"  HMAC-SHA256 Chain   : {'VALID (TAMPER-FREE)' if report['hmac_chain_intact'] else 'WARNING: BROKEN'} "
          f"({report['audit_log_entries_verified']} signed log entries)")
    print("-" * 78)
    if not report["users_verified"]:
        print("  Enrolled Clients    : None (Use Add Client in menu to register clients)")
    for u in report["users_verified"]:
        print(
            f"  [Client #{u['id']}] {u['name']} | {u['id_type']}: {u['id_number']} | DOB: {u['dob']} | "
            f"AES-256 ({u['embedding_dim']}-D): {'OK' if u['biometric_aes256_decrypted'] else 'PENDING'} | "
            f"SSH Sig: {'VERIFIED' if u['ssh_signature_valid'] else 'UNVERIFIED'}"
        )
    print("=" * 78)
    return report


# ==========================================
# GPIO (RASPBERRY PI DOOR RELAY) & DISPLAY
# ==========================================

_gpio_initialized = False
_gpio_lock = threading.Lock()


def ensure_raspberry_pi_display():
    """Ensure DISPLAY / Wayland environment variables are set only when owned by the current user."""
    if platform.system() != "Linux":
        return True

    uid = os.getuid() if hasattr(os, "getuid") else -1
    uid_dir = f"/run/user/{uid}" if uid >= 0 else ""
    if uid_dir and os.path.exists(uid_dir):
        os.environ.setdefault("XDG_RUNTIME_DIR", uid_dir)

    wayland_disp = os.environ.get("WAYLAND_DISPLAY")
    if wayland_disp:
        xdg_dir = os.environ.get("XDG_RUNTIME_DIR") or uid_dir
        wl_sock = os.path.join(xdg_dir, wayland_disp)
        if os.path.exists(wl_sock):
            try:
                if os.stat(wl_sock).st_uid == uid:
                    return True
            except OSError:
                pass
        os.environ.pop("WAYLAND_DISPLAY", None)

    disp = os.environ.get("DISPLAY", "").strip()
    if not disp and os.path.exists("/tmp/.X11-unix/X0"):
        try:
            if os.stat("/tmp/.X11-unix/X0").st_uid == uid:
                os.environ["DISPLAY"] = ":0"
                disp = ":0"
        except OSError:
            pass

    if not disp:
        return False

    if disp.startswith(":"):
        disp_num = disp[1:].split(".")[0]
        x_sock = f"/tmp/.X11-unix/X{disp_num}"
        if os.path.exists(x_sock):
            try:
                if os.stat(x_sock).st_uid != uid:
                    os.environ.pop("DISPLAY", None)
                    return False
            except OSError:
                os.environ.pop("DISPLAY", None)
                return False

    xset_bin = shutil.which("xset")
    if xset_bin:
        try:
            res = subprocess.run(
                [xset_bin, "-display", disp, "q"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            if res.returncode != 0:
                os.environ.pop("DISPLAY", None)
                return False
        except Exception:
            os.environ.pop("DISPLAY", None)
            return False

    return True


ensure_raspberry_pi_display()


def initialize_gpio():
    global _gpio_initialized
    if not GPIO_AVAILABLE:
        return
    with _gpio_lock:
        try:
            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(RELAY_PIN, GPIO.OUT)
            GPIO.output(RELAY_PIN, GPIO.LOW)
            _gpio_initialized = True
        except Exception:
            _gpio_initialized = False


def cleanup_gpio():
    global _gpio_initialized
    if not GPIO_AVAILABLE:
        return
    with _gpio_lock:
        was_init = _gpio_initialized
        _gpio_initialized = False
        if not was_init:
            return
        try:
            GPIO.output(RELAY_PIN, GPIO.LOW)
        except Exception:
            pass
        try:
            GPIO.cleanup()
        except Exception:
            pass


def unlock_door():
    global door_unlocked_until
    door_unlocked_until = time.time() + 5.0
    if not GPIO_AVAILABLE:
        return
    if not _gpio_initialized:
        initialize_gpio()

    def _gpio_pulse():
        with _gpio_lock:
            if not _gpio_initialized:
                return
            try:
                GPIO.output(RELAY_PIN, GPIO.HIGH)
                print("Door Unlocked (GPIO Pin 18 HIGH)")
            except Exception:
                return
        if stop_event.wait(5.0):
            return
        with _gpio_lock:
            if not _gpio_initialized or stop_event.is_set():
                return
            try:
                GPIO.output(RELAY_PIN, GPIO.LOW)
                print("Door Locked (GPIO Pin 18 LOW)")
            except Exception:
                pass

    threading.Thread(target=_gpio_pulse, daemon=True).start()


# ==========================================
# VISION & ML FACE RECOGNITION ENGINE
# ==========================================

class FaceVisionEngine:
    """Multi-backend face detection and recognition engine supporting:
    1. OpenCV YuNet (5-landmark deep detector) + Haar Cascade fallback
    2. OpenCV SFace (128-D deep face embedding)
    3. Scikit-Learn Supervised ML Ensemble (SVM + MLP + RandomForest + OneClassSVM)
    4. OpenCV LBPHFaceRecognizer local texture model
    """

    def __init__(self):
        ensure_vision_models()
        self.yunet = cv2.FaceDetectorYN.create(
            YUNET_MODEL_PATH, "", (320, 320), score_threshold=0.55, nms_threshold=0.3
        )
        self.sface = cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")
        self.haar = cv2.CascadeClassifier(HAAR_MODEL_PATH)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.lock = threading.Lock()

        self.ml_bundle = None
        self.lbph_recognizer = None
        self._load_trained_models_if_available()

    def _load_trained_models_if_available(self):
        if os.path.exists(ML_MODEL_PATH):
            try:
                self.ml_bundle = joblib.load(ML_MODEL_PATH)
            except Exception as e:
                print(f"[Warning] Could not load ML model bundle: {e}")
        if os.path.exists(LBPH_MODEL_PATH) and hasattr(cv2, "face"):
            try:
                self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.lbph_recognizer.read(LBPH_MODEL_PATH)
            except Exception:
                self.lbph_recognizer = None

    def preprocess_bgr(self, bgr_img):
        """Apply mild CLAHE luminance normalization for Logitech C270 webcam lighting."""
        if bgr_img is None or bgr_img.size == 0:
            return bgr_img
        ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq = self.clahe.apply(y)
        blended_y = cv2.addWeighted(y, 0.55, y_eq, 0.45, 0)
        return cv2.cvtColor(cv2.merge((blended_y, cr, cb)), cv2.COLOR_YCrCb2BGR)

    def detect_faces(self, bgr_img):
        """Detect faces and return list of YuNet-compatible face rows [x, y, w, h, ...]."""
        with self.lock:
            h, w = bgr_img.shape[:2]
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(bgr_img)
            if faces is not None and len(faces) > 0:
                return list(faces)

            # Fallback to CLAHE-enhanced image with YuNet
            enhanced = self.preprocess_bgr(bgr_img)
            _, faces = self.yunet.detect(enhanced)
            if faces is not None and len(faces) > 0:
                return list(faces)

            # Fallback to Haar Cascade
            gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            rects = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8, minSize=(75, 75))
            results = []
            for (x, y, fw, fh) in rects:
                # Construct synthetic 15-element YuNet row so alignCrop works
                row = np.zeros(15, dtype=np.float32)
                row[0], row[1], row[2], row[3] = x, y, fw, fh
                row[4], row[5] = x + 0.35 * fw, y + 0.38 * fh
                row[6], row[7] = x + 0.65 * fw, y + 0.38 * fh
                row[8], row[9] = x + 0.50 * fw, y + 0.55 * fh
                row[10], row[11] = x + 0.38 * fw, y + 0.72 * fh
                row[12], row[13] = x + 0.62 * fw, y + 0.72 * fh
                row[14] = 0.75
                results.append(row)
            return results

    def extract_embedding_and_crop(self, bgr_img, face_row):
        """Extract L2-normalized 128-D SFace embedding and 128x128 grayscale crop."""
        with self.lock:
            aligned_bgr = self.sface.alignCrop(bgr_img, face_row)
            feat = self.sface.feature(aligned_bgr).flatten().astype(np.float32)
            norm = np.linalg.norm(feat)
            if norm > 1e-8:
                feat = feat / norm
            gray_crop = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
            gray_crop = cv2.resize(gray_crop, (128, 128))
            gray_crop = self.clahe.apply(gray_crop)
            return feat, gray_crop, aligned_bgr

    def predict_identity(self, feat_128, gray_crop_128=None):
        """Verify a detected face against ALL enrolled database clients using:
        1. Per-client 128-D SFace cosine similarity (templates + AES-256 decrypted DB centroids)
        2. Open-Set Binary ML Ensemble (Authorized Client vs. Impostor/Stranger)
        3. Multi-Class Client Identification ML Ensemble (when 2+ clients are registered)
        4. Multi-Label OpenCV LBPH local texture recognizer

        Returns:
            (matched_name, display_confidence, is_match, metrics_dict)
            where `metrics_dict["client"]` contains the matched client's full database
            profile (`id`, `name`, `dob`, `id_type`, `id_number`, `role`, `portrait_path`).
        """
        has_bundle_templates = (
            self.ml_bundle is not None
            and bool(self.ml_bundle.get("user_templates"))
        )
        if not has_bundle_templates and not known_client_records:
            return "UNKNOWN", 0.05, False, {
                "cosine_similarity": 0.0,
                "ml_probability": 0.0,
                "lbph_score": 0.0,
                "client": None,
            }

        feat_norm = feat_128 / max(np.linalg.norm(feat_128), 1e-8)

        # Evaluate per-client similarity across all enrolled clients in DB & ML bundle
        best_uid = None
        best_cos = -1.0
        best_max_sim = -1.0
        best_db_sim = -1.0

        bundle_templates = self.ml_bundle.get("user_templates", {}) if self.ml_bundle else {}
        bundle_centroids = self.ml_bundle.get("user_centroids", {}) if self.ml_bundle else {}
        bundle_profiles = self.ml_bundle.get("client_profiles", {}) if self.ml_bundle else {}

        candidate_uids = set(known_client_records.keys()) | set(bundle_templates.keys())
        for uid in candidate_uids:
            db_rec = known_client_records.get(uid)
            db_sim = 0.0
            if db_rec is not None and db_rec.get("encoding") is not None:
                db_vec = db_rec["encoding"]
                db_norm = db_vec / max(np.linalg.norm(db_vec), 1e-8)
                db_sim = float(np.dot(db_norm, feat_norm))

            u_embs = bundle_templates.get(uid)
            if u_embs is not None and len(u_embs) > 0:
                embs_arr = np.asarray(u_embs, dtype=np.float32)
                sims = embs_arr @ feat_norm
                u_max = float(np.max(sims))
                u_top3 = float(np.mean(np.sort(sims)[-min(3, len(sims)):]))
                u_cent = bundle_centroids.get(uid)
                if u_cent is None:
                    u_cent = np.mean(embs_arr, axis=0)
                    u_cent = u_cent / max(np.linalg.norm(u_cent), 1e-8)
                u_cent_sim = float(np.dot(u_cent, feat_norm))
                u_cos = max(db_sim, 0.55 * u_top3 + 0.25 * u_max + 0.20 * u_cent_sim)
            elif db_sim > 0.0:
                u_max = db_sim
                u_cos = db_sim
            else:
                continue

            if u_cos > best_cos:
                best_cos = u_cos
                best_uid = uid
                best_max_sim = u_max
                best_db_sim = db_sim

        if best_uid is None:
            return "UNKNOWN", 0.05, False, {
                "cosine_similarity": 0.0,
                "ml_probability": 0.0,
                "lbph_score": 0.0,
                "client": None,
            }

        # 2. Supervised Scikit-Learn ML Ensemble probabilities
        auth_ml_prob = max(0.0, best_cos)
        if self.ml_bundle is not None and self.ml_bundle.get("classifier") is not None:
            clf = self.ml_bundle["classifier"]
            probs = clf.predict_proba(feat_norm.reshape(1, -1))[0]
            auth_ml_prob = float(probs[1])

        id_ml_prob = auth_ml_prob
        if self.ml_bundle is not None and self.ml_bundle.get("identity_classifier") is not None:
            id_clf = self.ml_bundle["identity_classifier"]
            id_probs = id_clf.predict_proba(feat_norm.reshape(1, -1))[0]
            classes_list = list(id_clf.classes_)
            if best_uid in classes_list:
                id_ml_prob = float(id_probs[classes_list.index(best_uid)])

        ml_prob = 0.60 * auth_ml_prob + 0.40 * id_ml_prob

        # 3. Multi-label LBPH local texture score (label == client's user_id)
        lbph_score = max(0.0, best_cos)
        if self.lbph_recognizer is not None and gray_crop_128 is not None:
            try:
                label, dist = self.lbph_recognizer.predict(gray_crop_128)
                if int(label) == int(best_uid) or (int(label) == 1 and len(candidate_uids) == 1):
                    lbph_score = max(0.0, min(1.0, (115.0 - dist) / 75.0))
                else:
                    lbph_score = max(0.0, min(0.35, (85.0 - dist) / 85.0))
            except Exception:
                pass

        # Combined decision score across deep metric learning, supervised ML ensemble, and LBPH
        combined_confidence = 0.50 * best_cos + 0.40 * ml_prob + 0.10 * lbph_score
        is_match = (
            (best_cos >= COSINE_MATCH_THRESHOLD and auth_ml_prob >= ML_PROBABILITY_THRESHOLD)
            or (best_cos >= 0.50)
            or (best_max_sim >= 0.52)
            or (best_db_sim >= 0.48)
        )

        # Resolve latest biographical info from live DB cache (falling back to bundle snapshot)
        client_info = known_client_records.get(best_uid) or bundle_profiles.get(best_uid) or {
            "id": best_uid,
            "name": str(best_uid),
            "dob": "Not Specified",
            "id_type": "ID",
            "id_number": "N/A",
            "role": "CLIENT",
            "portrait_path": "",
        }

        if is_match:
            display_conf = min(0.995, max(0.75, 0.55 + 0.50 * combined_confidence))
            return client_info["name"], display_conf, True, {
                "cosine_similarity": round(best_cos, 4),
                "ml_probability": round(ml_prob, 4),
                "auth_ml_probability": round(auth_ml_prob, 4),
                "identity_ml_probability": round(id_ml_prob, 4),
                "lbph_score": round(lbph_score, 4),
                "client_id": best_uid,
                "client": client_info,
            }
        else:
            display_conf = max(0.05, min(0.45, max(0.05, combined_confidence)))
            return "UNKNOWN", display_conf, False, {
                "cosine_similarity": round(max(0.0, best_cos), 4),
                "ml_probability": round(ml_prob, 4),
                "lbph_score": round(lbph_score, 4),
                "client_id": None,
                "client": None,
            }


vision_engine = None


def get_vision_engine():
    global vision_engine
    if vision_engine is None:
        vision_engine = FaceVisionEngine()
    return vision_engine


# ==========================================
# IMAGE LOADING & ML TRAINING PIPELINE
# ==========================================

def load_image_any_format(filepath):
    """Load .jpg, .jpeg, .png, or .heic image with automatic EXIF orientation correction."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".heic", ".heif", ".jpg", ".jpeg", ".png"):
        im = Image.open(filepath)
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        scale = 960.0 / max(w, h)
        if scale < 1.0:
            im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    return cv2.imread(filepath)


def augment_face_for_c270(aligned_bgr):
    """Generate webcam-realistic augmentations simulating Logitech C270 lighting & optics."""
    augmented = [aligned_bgr]
    # 1. Horizontal mirror
    augmented.append(cv2.flip(aligned_bgr, 1))
    # 2. Warmer / dimmer indoor lighting
    augmented.append(cv2.convertScaleAbs(aligned_bgr, alpha=0.88, beta=-12))
    # 3. Brighter / higher contrast webcam auto-exposure
    augmented.append(cv2.convertScaleAbs(aligned_bgr, alpha=1.15, beta=14))
    # 4. Slight 480p USB sensor softness
    augmented.append(cv2.GaussianBlur(aligned_bgr, (3, 3), 0.7))
    return augmented


def _get_folders_signature():
    """Return a deterministic signature of media files across Shahzad's dataset,
    `users/`, and all per-client subdirectories (`users/clients/*`)."""
    entries = []
    if os.path.exists(SHAHZAD_IMAGES_FOLDER):
        for fname in sorted(os.listdir(SHAHZAD_IMAGES_FOLDER)):
            if fname.lower().endswith(SUPPORTED_MEDIA_EXTS):
                fpath = os.path.join(SHAHZAD_IMAGES_FOLDER, fname)
                try:
                    st = os.stat(fpath)
                    entries.append((fpath, st.st_mtime_ns, st.st_size))
                except OSError:
                    pass
    if os.path.exists(USERS_FOLDER):
        for root_dir, _, files in os.walk(USERS_FOLDER):
            for fname in sorted(files):
                if fname.lower().endswith(SUPPORTED_MEDIA_EXTS) and not fname.startswith("_portrait_thumb"):
                    fpath = os.path.join(root_dir, fname)
                    try:
                        st = os.stat(fpath)
                        entries.append((fpath, st.st_mtime_ns, st.st_size))
                    except OSError:
                        pass
    return tuple(sorted(entries))


_last_trained_signature = None
_training_lock = threading.Lock()


def _auto_register_dropped_user_images():
    """If a user manually drops a standalone image file (e.g. `Alice_Jones.jpg`) into
    top-level `users/`, register it once as a client record so it enters ML training
    without re-importing clients that were later deleted via the CRUD menu."""
    if not os.path.isdir(USERS_FOLDER):
        return
    conn = _get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT value FROM system_meta WHERE key = 'imported_top_users_files'")
    row = cur.fetchone()
    imported_set = set(json.loads(row[0])) if (row and row[0]) else {"Shahzad_Sadruddin.jpg"}

    cur.execute("SELECT LOWER(name) FROM users")
    existing_names = {r[0] for r in cur.fetchall()}
    conn.close()

    changed = False
    for fname in sorted(os.listdir(USERS_FOLDER)):
        fpath = os.path.join(USERS_FOLDER, fname)
        if not os.path.isfile(fpath) or not fname.lower().endswith(SUPPORTED_IMAGE_EXTS):
            continue
        if fname in imported_set or "shahzad" in fname.lower():
            imported_set.add(fname)
            continue
        derived_name = os.path.splitext(fname)[0].replace("_", " ").strip()
        if derived_name and derived_name.lower() not in existing_names:
            try:
                add_client_record(
                    name=derived_name,
                    dob="Not Specified",
                    id_type="University ID",
                    id_number="PENDING",
                    image_sources=[fpath],
                    role="CLIENT",
                    auto_train=False,
                )
                existing_names.add(derived_name.lower())
            except Exception as e:
                print(f"  [Auto-Import Notice] {fname}: {e}")
        imported_set.add(fname)
        changed = True

    if changed:
        conn = _get_db_connection()
        conn.execute(
            "INSERT OR REPLACE INTO system_meta(key, value) VALUES ('imported_top_users_files', ?)",
            (json.dumps(sorted(imported_set)),),
        )
        conn.commit()
        conn.close()


def _sync_in_memory_clients_from_db():
    """Load and decrypt all registered client records & AES-256-GCM biometric vectors
    from `face_system.db` into fast in-memory lookup structures."""
    global known_face_encodings, known_face_names, known_client_records

    sec = get_security_manager()
    conn = _get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, name, dob, id_type, id_number, student_id, role,
               image_path, images_dir, encrypted_encoding, encoding_sha256
        FROM users
        ORDER BY id ASC
        """
    )
    rows = cursor.fetchall()
    conn.close()

    new_encodings = []
    new_names = []
    new_records = {}

    for uid, name, dob, id_type, id_num, stu_id, role, enc_img, imgs_dir, enc_token, sha_hex in rows:
        vec = None
        if enc_token:
            try:
                vec = sec.decrypt_biometric_vector(enc_token, expected_sha256=sha_hex)
                new_encodings.append(vec)
                new_names.append(name)
            except Exception as e:
                print(f"  [Warning] Failed to decrypt biometric template for {name}: {e}")

        effective_id = (id_num or "").strip() or (stu_id or "").strip() or "N/A"
        new_records[uid] = {
            "id": uid,
            "name": name,
            "dob": (dob or "Not Specified").strip(),
            "id_type": (id_type or "University ID").strip(),
            "id_number": effective_id,
            "role": (role or "CLIENT").strip(),
            "portrait_path": decrypt_path_safe(enc_img),
            "images_dir": imgs_dir or "",
            "encoding": vec,
        }

    known_face_encodings = new_encodings
    known_face_names = new_names
    known_client_records = new_records


def train_ml_model(images_folder=SHAHZAD_IMAGES_FOLDER):
    """Train the multi-client Machine Learning pipeline across ALL clients registered
    in `face_system.db`:
      1. Extracts 128-D SFace embeddings + C270 webcam augmentations for every client's
         enrolled images/videos (using incremental disk cache for instant unchanged reads).
      2. Encrypts each client's updated centroid biometric template (AES-256-GCM + Fernet)
         and signs the client record with OpenSSH Ed25519.
      3. Trains a balanced Open-Set Verification Ensemble (RBF-SVM + MLP + Random Forest)
         + OneClassSVM to separate registered clients from unknown impostors.
      4. Trains a Multi-Class Client Identification Ensemble (when 2+ clients exist) +
         Multi-Label OpenCV LBPH local texture recognizer.
    """
    global _last_trained_signature

    with _training_lock:
        ensure_directories()
        initialize_database()
        _auto_register_dropped_user_images()
        engine = get_vision_engine()
        sec = get_security_manager()

        clients = get_all_clients()
        print("\n" + "=" * 76)
        print(f"  TRAINING MULTI-CLIENT ML MODELS ({len(clients)} REGISTERED DATABASE CLIENT(S))")
        print("=" * 76)

        # Load incremental feature extraction cache so unchanged HEIC/MP4/JPG files are fast
        feat_cache = {}
        if os.path.exists(FEATURE_CACHE_PATH):
            try:
                feat_cache = joblib.load(FEATURE_CACHE_PATH)
            except Exception:
                feat_cache = {}
        cache_dirty = False

        def _extract_file_faces_cached(fpath, is_video=False):
            nonlocal cache_dirty
            try:
                st = os.stat(fpath)
                cache_key = (fpath, st.st_mtime_ns, st.st_size)
            except OSError:
                return []
            if cache_key in feat_cache:
                return feat_cache[cache_key]

            extracted = []
            if not is_video:
                bgr = load_image_any_format(fpath)
                if bgr is not None:
                    faces = engine.detect_faces(bgr)
                    for face_row in faces:
                        feat, gray_crop, aligned_bgr = engine.extract_embedding_and_crop(bgr, face_row)
                        aug_feats = []
                        for aug_bgr in augment_face_for_c270(aligned_bgr)[1:]:
                            with engine.lock:
                                af = engine.sface.feature(aug_bgr).flatten().astype(np.float32)
                                af = af / max(np.linalg.norm(af), 1e-8)
                            aug_feats.append(af)
                        extracted.append({
                            "feat": feat,
                            "gray_crop": gray_crop,
                            "aug_feats": aug_feats,
                            "num_faces_in_img": len(faces),
                        })
            else:
                cap = cv2.VideoCapture(fpath)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                sample_indices = [max(0, total_frames // 3), max(0, (2 * total_frames) // 3)]
                for f_idx in sample_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        continue
                    h, w = frame.shape[:2]
                    scale = 720.0 / max(w, h)
                    if scale < 1.0:
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    faces = engine.detect_faces(frame)
                    for face_row in faces:
                        feat, gray_crop, _ = engine.extract_embedding_and_crop(frame, face_row)
                        extracted.append({
                            "feat": feat,
                            "gray_crop": gray_crop,
                            "aug_feats": [],
                            "num_faces_in_img": len(faces),
                        })
                cap.release()

            feat_cache[cache_key] = extracted
            cache_dirty = True
            return extracted

        # Anchor vector for filtering Shahzad's multi-person group photos when Shahzad dataset is used
        shahzad_anchor_feat = None
        if os.path.isdir(images_folder):
            for candidate in ("COLOR_POP.jpg", "IMG_0336.HEIC", "IMG_0321.HEIC", "IMG_0318.HEIC"):
                cpath = os.path.join(images_folder, candidate)
                if os.path.exists(cpath):
                    items = _extract_file_faces_cached(cpath, is_video=False)
                    if items:
                        shahzad_anchor_feat = items[0]["feat"]
                        break

        user_templates = {}       # uid -> list of 128-D embeddings
        user_gray_crops = {}      # uid -> list of 128x128 grayscale crops
        user_centroids = {}       # uid -> 128-D normalized centroid
        client_profiles = {}      # uid -> metadata dict
        raw_neg_candidates = []   # list of (feat, gray_crop_or_None)

        conn = _get_db_connection()
        cursor = conn.cursor()

        for client in clients:
            uid = client["id"]
            uname = client["name"]
            c_dir = client["images_dir"]
            embs_u = []
            crops_u = []
            portrait_path = client["portrait_path"]

            is_shahzad_dataset = (
                c_dir
                and os.path.isdir(images_folder)
                and os.path.abspath(c_dir) == os.path.abspath(images_folder)
            )

            if is_shahzad_dataset:
                # Ensure Shahzad's clean ID reference portrait exists in users/Shahzad_Sadruddin.jpg
                user_ref_jpg = os.path.join(USERS_FOLDER, "Shahzad_Sadruddin.jpg")
                if not os.path.exists(user_ref_jpg):
                    p_src = os.path.join(images_folder, "IMG_0321.HEIC")
                    if os.path.exists(p_src):
                        p_bgr = load_image_any_format(p_src)
                        p_faces = engine.detect_faces(p_bgr)
                        thumb = _crop_portrait_thumbnail(p_bgr, p_faces[0] if p_faces else None)
                        cv2.imwrite(user_ref_jpg, thumb)
                if not portrait_path or not os.path.exists(portrait_path):
                    portrait_path = user_ref_jpg

                all_files = sorted(os.listdir(images_folder))
                still_files = [f for f in all_files if f.lower().endswith(SUPPORTED_IMAGE_EXTS)]
                video_files = [f for f in all_files if f.lower().endswith(".mp4")]

                for fname in still_files:
                    fpath = os.path.join(images_folder, fname)
                    try:
                        items = _extract_file_faces_cached(fpath, is_video=False)
                        for item in items:
                            feat = item["feat"]
                            gray_crop = item["gray_crop"]
                            aug_feats = item["aug_feats"]
                            num_faces = item.get("num_faces_in_img", 1)
                            sim_anchor = float(np.dot(feat, shahzad_anchor_feat)) if shahzad_anchor_feat is not None else 1.0
                            is_single = (num_faces == 1)
                            is_c270 = fname.startswith("C270_") or fname.startswith("enrolled_")
                            if sim_anchor >= 0.38 or is_single or is_c270:
                                embs_u.append(feat)
                                crops_u.append(gray_crop)
                                embs_u.extend(aug_feats)
                            elif num_faces > 1 and sim_anchor < 0.25:
                                raw_neg_candidates.append((feat, gray_crop))
                                for af in aug_feats[:2]:
                                    raw_neg_candidates.append((af, None))
                    except Exception as e:
                        print(f"  [Skip] {fname}: {e}")

                for vname in video_files:
                    vpath = os.path.join(images_folder, vname)
                    try:
                        items = _extract_file_faces_cached(vpath, is_video=True)
                        for item in items:
                            feat = item["feat"]
                            gray_crop = item["gray_crop"]
                            sim_anchor = float(np.dot(feat, shahzad_anchor_feat)) if shahzad_anchor_feat is not None else 1.0
                            if sim_anchor >= 0.42:
                                embs_u.append(feat)
                                crops_u.append(gray_crop)
                            elif sim_anchor < 0.22:
                                raw_neg_candidates.append((feat, gray_crop))
                    except Exception:
                        pass

            # Also gather any client-specific images stored in `client_images` or `users/clients/client_<uid>_*`
            candidate_paths = []
            cursor.execute("SELECT file_path FROM client_images WHERE user_id = ? ORDER BY id ASC", (uid,))
            for (enc_fp,) in cursor.fetchall():
                dec_fp = decrypt_path_safe(enc_fp)
                if dec_fp and os.path.isfile(dec_fp):
                    candidate_paths.append(os.path.abspath(dec_fp))

            extra_dirs = []
            if c_dir and not is_shahzad_dataset and os.path.isdir(c_dir):
                extra_dirs.append(c_dir)
            managed_sub = os.path.join(CLIENTS_IMAGES_ROOT, f"client_{uid}_{_slugify_name(uname)}")
            if os.path.isdir(managed_sub) and managed_sub not in extra_dirs:
                extra_dirs.append(managed_sub)

            for edir in extra_dirs:
                for fn in sorted(os.listdir(edir)):
                    if fn.startswith("_portrait_thumb"):
                        continue
                    if fn.lower().endswith(SUPPORTED_MEDIA_EXTS):
                        candidate_paths.append(os.path.abspath(os.path.join(edir, fn)))

            # Fallback to portrait image itself if that is the only file for this client
            if not candidate_paths and not is_shahzad_dataset and portrait_path and os.path.isfile(portrait_path):
                candidate_paths.append(os.path.abspath(portrait_path))

            seen_paths = set()
            first_valid_source = None
            for mpath in candidate_paths:
                if mpath in seen_paths:
                    continue
                seen_paths.add(mpath)
                try:
                    items = _extract_file_faces_cached(mpath, is_video=mpath.lower().endswith(".mp4"))
                    if not items:
                        continue
                    primary_item = items[0]
                    embs_u.append(primary_item["feat"])
                    crops_u.append(primary_item["gray_crop"])
                    embs_u.extend(primary_item["aug_feats"])
                    if first_valid_source is None and not mpath.lower().endswith(".mp4"):
                        first_valid_source = mpath
                except Exception as e:
                    print(f"  [Skip client media] {mpath}: {e}")

            if (not portrait_path or not os.path.exists(portrait_path)) and first_valid_source:
                os.makedirs(managed_sub, exist_ok=True)
                p_bgr = load_image_any_format(first_valid_source)
                if p_bgr is not None:
                    p_faces = engine.detect_faces(p_bgr)
                    thumb = _crop_portrait_thumbnail(p_bgr, p_faces[0] if p_faces else None)
                    portrait_path = os.path.join(managed_sub, "_portrait_thumb.jpg")
                    cv2.imwrite(portrait_path, thumb)

            if len(embs_u) > 0:
                # Ensure >= 6 vectors per client so 5-fold Stratified CV & Platt probability scaling always succeed
                rng_u = np.random.default_rng(2518306 + int(uid))
                while len(embs_u) < 6:
                    jittered = embs_u[0] + rng_u.normal(0, 0.012, size=(128,)).astype(np.float32)
                    jittered = jittered / max(np.linalg.norm(jittered), 1e-8)
                    embs_u.append(jittered)

                u_arr = np.array(embs_u, dtype=np.float32)
                u_cent = np.mean(u_arr, axis=0)
                u_cent = u_cent / max(np.linalg.norm(u_cent), 1e-8)

                user_templates[uid] = u_arr
                user_gray_crops[uid] = crops_u
                user_centroids[uid] = u_cent

                # Persist updated AES-256-GCM centroid & OpenSSH Ed25519 signature in `users`
                enc_vec, sha_hex = sec.encrypt_biometric_vector(u_cent)
                enc_portrait = sec.encrypt_text(portrait_path) if portrait_path else ""
                payload = _build_user_ssh_payload(
                    uname, client["dob"], client["id_type"], client["id_number"],
                    client["role"], sha_hex, sec.ssh_fingerprint
                )
                ssh_sig = sec.sign_data_ssh(payload)
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute(
                    """
                    UPDATE users
                    SET image_path = CASE WHEN ? != '' THEN ? ELSE image_path END,
                        encrypted_encoding = ?, encoding_sha256 = ?,
                        ssh_key_fingerprint = ?, ssh_signature = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (enc_portrait, enc_portrait, enc_vec, sha_hex, sec.ssh_fingerprint, ssh_sig, now_str, uid),
                )

                client_profiles[uid] = {
                    "id": uid,
                    "name": uname,
                    "dob": client["dob"],
                    "id_type": client["id_type"],
                    "id_number": client["id_number"],
                    "role": client["role"],
                    "portrait_path": portrait_path,
                }
                print(
                    f"  [Client #{uid}] {uname} ({client['id_type']}: {client['id_number']}, DOB: {client['dob']}) "
                    f"-> {len(u_arr)} face embeddings enrolled"
                )
            else:
                print(
                    f"  [Client #{uid}] {uname} -> 0 valid face images yet (add images via menu to enable ML match)"
                )

        conn.commit()
        conn.close()

        # Also extract real background/non-client faces from IMG_0304.JPG if not already collected
        group_photo = os.path.join(images_folder, "IMG_0304.JPG")
        if not raw_neg_candidates and os.path.exists(group_photo):
            for item in _extract_file_faces_cached(group_photo, is_video=False):
                raw_neg_candidates.append((item["feat"], item["gray_crop"]))

        if cache_dirty:
            try:
                joblib.dump(feat_cache, FEATURE_CACHE_PATH)
            except Exception:
                pass

        # Handle edge case where 0 clients currently have face images
        if len(user_templates) == 0:
            empty_bundle = {
                "owner_name": OWNER_NAME,
                "student_id": OWNER_STUDENT_ID,
                "classifier": None,
                "identity_classifier": None,
                "one_class_svm": None,
                "centroid": None,
                "positive_embeddings": np.zeros((0, 128), dtype=np.float32),
                "user_templates": {},
                "user_centroids": {},
                "client_profiles": {},
                "num_positive": 0,
                "num_negative": 0,
                "train_accuracy": 0.0,
                "cv_accuracy": 0.0,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            joblib.dump(empty_bundle, ML_MODEL_PATH)
            engine.ml_bundle = empty_bundle
            engine.lbph_recognizer = None
            _sync_in_memory_clients_from_db()
            _last_trained_signature = _get_folders_signature()
            print("  [Notice] No client face embeddings currently enrolled; all faces will show RED (UNKNOWN).")
            print("=" * 76)
            return empty_bundle

        # Filter real negative faces so none of them collide with ANY enrolled database client!
        negative_embeddings = []
        negative_gray_crops = []
        all_centroids_matrix = np.vstack(list(user_centroids.values()))
        for neg_feat, neg_crop in raw_neg_candidates:
            max_sim_to_any_client = float(np.max(all_centroids_matrix @ neg_feat))
            also_close_template = any(
                float(np.max(u_embs @ neg_feat)) >= 0.34 for u_embs in user_templates.values()
            )
            if max_sim_to_any_client < 0.30 and not also_close_template:
                negative_embeddings.append(neg_feat)
                if neg_crop is not None:
                    negative_gray_crops.append(neg_crop)

        # Build class-balanced positive training matrix so a newly added client with 1 photo
        # has equal ML representation alongside a client with 50+ photos!
        rng = np.random.default_rng(2518306)
        max_raw_count = max(len(v) for v in user_templates.values())
        target_per_client = min(90, max(24, max_raw_count // 2))

        balanced_pos_list = []
        balanced_uid_labels = []
        for uid, u_arr in user_templates.items():
            if len(u_arr) >= target_per_client:
                sel_idx = np.linspace(0, len(u_arr) - 1, target_per_client, dtype=int)
                sampled = u_arr[sel_idx]
            else:
                reps = [u_arr[i % len(u_arr)] for i in range(target_per_client)]
                sampled_list = list(u_arr)
                for base_vec in reps[len(u_arr):]:
                    jit = base_vec + rng.normal(0, 0.010, size=(128,)).astype(np.float32)
                    jit = jit / max(np.linalg.norm(jit), 1e-8)
                    sampled_list.append(jit)
                sampled = np.array(sampled_list, dtype=np.float32)
            balanced_pos_list.append(sampled)
            balanced_uid_labels.extend([int(uid)] * len(sampled))

        pos_arr = np.vstack(balanced_pos_list)
        all_raw_pos = np.vstack(list(user_templates.values()))
        global_centroid = np.mean(pos_arr, axis=0)
        global_centroid = global_centroid / max(np.linalg.norm(global_centroid), 1e-8)

        # Supplement real negative faces with diverse orthogonal unit-sphere impostor embeddings
        target_neg_count = max(len(pos_arr), 40)
        while len(negative_embeddings) < target_neg_count:
            rand_vec = rng.normal(0, 1, size=(128,)).astype(np.float32)
            rand_vec = rand_vec / max(np.linalg.norm(rand_vec), 1e-8)
            if float(np.max(all_centroids_matrix @ rand_vec)) < 0.22:
                negative_embeddings.append(rand_vec)

        neg_arr = np.array(negative_embeddings, dtype=np.float32)

        X_auth = np.vstack([pos_arr, neg_arr])
        y_auth = np.hstack([
            np.ones(len(pos_arr), dtype=np.int32),
            np.zeros(len(neg_arr), dtype=np.int32),
        ])

        # Step 4a: Train Open-Set Authorized-vs-Impostor Ensemble (SVM + MLP + Random Forest)
        svm_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
        ])
        mlp_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)),
        ])
        rf_clf = RandomForestClassifier(n_estimators=120, max_depth=12, class_weight="balanced", random_state=42)

        ensemble_clf = VotingClassifier(
            estimators=[("svm", svm_clf), ("mlp", mlp_clf), ("rf", rf_clf)],
            voting="soft",
            weights=[0.45, 0.35, 0.20],
        )
        ensemble_clf.fit(X_auth, y_auth)

        # Step 4b: Train Multi-Class Client Identification Ensemble when 2+ clients are registered
        identity_clf = None
        if len(user_templates) >= 2:
            y_id = np.array(balanced_uid_labels, dtype=np.int32)
            id_svm = Pipeline([
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
            ])
            id_mlp = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)),
            ])
            id_rf = RandomForestClassifier(n_estimators=120, max_depth=12, class_weight="balanced", random_state=42)
            identity_clf = VotingClassifier(
                estimators=[("svm", id_svm), ("mlp", id_mlp), ("rf", id_rf)],
                voting="soft",
                weights=[0.45, 0.35, 0.20],
            )
            identity_clf.fit(pos_arr, y_id)

        oc_svm = OneClassSVM(kernel="rbf", nu=0.08, gamma="scale")
        oc_svm.fit(pos_arr)

        preds = ensemble_clf.predict(X_auth)
        train_acc = float(accuracy_score(y_auth, preds))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(ensemble_clf, X_auth, y_auth, cv=cv, scoring="accuracy")
        cv_acc = float(np.mean(cv_scores))

        # Step 5: Train Multi-Label OpenCV LBPH Face Recognizer (label = client user_id, 0 = impostor)
        lbph_imgs = []
        lbph_labels = []
        for uid, crops in user_gray_crops.items():
            for crop in crops:
                lbph_imgs.append(crop)
                lbph_labels.append(int(uid))
        for ncrop in negative_gray_crops:
            lbph_imgs.append(ncrop)
            lbph_labels.append(0)

        if hasattr(cv2, "face") and len(lbph_imgs) > 0:
            lbph = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
            lbph.train(lbph_imgs, np.array(lbph_labels, dtype=np.int32))
            lbph.write(LBPH_MODEL_PATH)
            engine.lbph_recognizer = lbph

        # Save trained multi-client ML bundle
        enrolled_names = [client_profiles[uid]["name"] for uid in user_templates.keys()]
        ml_bundle = {
            "owner_name": ", ".join(enrolled_names),
            "student_id": OWNER_STUDENT_ID,
            "classifier": ensemble_clf,
            "identity_classifier": identity_clf,
            "one_class_svm": oc_svm,
            "centroid": global_centroid,
            "positive_embeddings": all_raw_pos,
            "user_templates": user_templates,
            "user_centroids": user_centroids,
            "client_profiles": client_profiles,
            "num_positive": int(len(all_raw_pos)),
            "num_negative": int(len(neg_arr)),
            "train_accuracy": train_acc,
            "cv_accuracy": cv_acc,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(ml_bundle, ML_MODEL_PATH)
        engine.ml_bundle = ml_bundle

        with open(ML_MODEL_PATH, "rb") as f:
            model_sha256 = hashlib.sha256(f.read()).hexdigest()

        reg_sig = sec.sign_data_ssh(f"{ML_MODEL_PATH}|{model_sha256}|{train_acc:.4f}|{cv_acc:.4f}")
        conn = _get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO ml_models_registry(
                model_name, owner_name, positive_samples, negative_samples,
                train_accuracy, cv_accuracy, model_path, model_sha256, ssh_signature
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"Multi-Client SFace128 + Sklearn VotingEnsemble ({len(user_templates)} clients) + LBPH",
                ", ".join(enrolled_names)[:120],
                int(len(all_raw_pos)),
                int(len(neg_arr)),
                train_acc,
                cv_acc,
                ML_MODEL_PATH,
                model_sha256,
                reg_sig,
            ),
        )
        conn.commit()
        conn.close()

        _sync_in_memory_clients_from_db()
        _last_trained_signature = _get_folders_signature()

        print(f"  [+] Enrolled Active Clients                     : {enrolled_names}")
        print(f"  [+] Total Client Face Embeddings (+ C270 Augs)  : {len(all_raw_pos)}")
        print(f"  [+] Balanced ML Training Samples (Pos / Neg)    : {len(pos_arr)} / {len(neg_arr)}")
        print(f"  [+] Multi-Class Identity Classifier Active      : {'YES' if identity_clf is not None else 'SINGLE-CLIENT MODE'}")
        print(f"  [+] Training Accuracy                           : {train_acc * 100:.2f}%")
        print(f"  [+] 5-Fold Stratified Cross-Validation Accuracy : {cv_acc * 100:.2f}%")
        print(f"  [+] Saved ML Model Bundle                       : {ML_MODEL_PATH}")
        print(f"  [+] Encrypted Biometrics & SSH Sig Stored in DB : {DATABASE_FILE}")
        print("=" * 76)

        return ml_bundle


# ==========================================
# LOAD REGISTERED USERS FROM ENCRYPTED DB / FOLDER
# ==========================================

def load_registered_users(auto_train=True):
    """Load and decrypt all registered client records and biometric templates from
    `face_system.db`, optionally training/updating the multi-client ML models first."""
    ensure_directories()
    initialize_database()
    engine = get_vision_engine()

    if auto_train or not os.path.exists(ML_MODEL_PATH):
        train_ml_model(SHAHZAD_IMAGES_FOLDER)
    else:
        _sync_in_memory_clients_from_db()

    print(f"Loaded {len(known_client_records)} client record(s) from encrypted database ({DATABASE_FILE}):")
    for uid, rec in known_client_records.items():
        status_str = "128-D AES-256-GCM READY" if rec["encoding"] is not None else "NO FACE IMAGES YET"
        print(
            f"  [Client #{uid}] {rec['name']} | {rec['id_type']}: {rec['id_number']} | "
            f"DOB: {rec['dob']} -> {status_str}"
        )


# ==========================================
# SAVE UNKNOWN FACE
# ==========================================

def save_unknown_face(frame):
    ensure_directories()
    filename = datetime.now().strftime("unknown_%Y%m%d_%H%M%S.jpg")
    filepath = os.path.join(UNKNOWN_FOLDER, filename)
    cv2.imwrite(filepath, frame)
    print(f"Unknown face saved: {filepath}")
    return filepath


# ==========================================
# LOGITECH C270 CAMERA AUTO-DETECTION (RPi V4L2 & WINDOWS)
# ==========================================

def open_logitech_c270_camera():
    """Locate and open Logitech C270 HD Webcam on Raspberry Pi (V4L2) or Windows."""
    candidate_indices = [0, 1, 2]

    # On Linux / Raspberry Pi, inspect /sys/class/video4linux for Logitech C270
    if platform.system() == "Linux" and os.path.exists("/sys/class/video4linux"):
        c270_indices = []
        for dev in sorted(os.listdir("/sys/class/video4linux")):
            name_file = f"/sys/class/video4linux/{dev}/name"
            if os.path.exists(name_file) and dev.startswith("video"):
                try:
                    with open(name_file, "r", encoding="utf-8") as f:
                        dev_name = f.read().strip()
                    idx = int(dev.replace("video", ""))
                    if any(k in dev_name.lower() for k in ("c270", "logitech", "webcam", "hd")):
                        c270_indices.append(idx)
                except Exception:
                    pass
        if c270_indices:
            candidate_indices = c270_indices + [i for i in candidate_indices if i not in c270_indices]

    backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if platform.system() == "Linux" else [cv2.CAP_DSHOW, cv2.CAP_ANY]

    for idx in candidate_indices:
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    # Warm up camera sensor
                    for _ in range(3):
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            print(f"[Camera] Connected to {CAMERA_MODEL_NAME} (index={idx})")
                            return cap
                    cap.release()
            except Exception:
                pass
    return None


# ==========================================
# DASHBOARD UI RENDERER (MULTI-CLIENT GREEN/RED + DB PERSON CARD)
# ==========================================
# Detailed Notes:
# - Renders a 1200x680 security HUD combining:
#     1. Left Panel: 640x480 live camera feed with GREEN bounding boxes (Name + ID#)
#        for ML-verified database clients and RED bounding boxes for unknown faces.
#     2. Right Panel:
#        - Top status banner (GREEN = Verified in Database, RED = Not in Database)
#        - Current Camera Face Image framed in GREEN (verified) or RED (unverified)
#        - Matched Person's Stored Database Portrait framed in GREEN (or RED No-Match)
#        - Database Client Profile Card displaying Name, Government/University ID#,
#          Date of Birth (DOB), and Role
#        - ML Ensemble confidence bar, AES-256/SSH security telemetry, and HMAC logs.
# ==========================================

_cached_reference_portrait = None


def resize_to_camera_aspect(bgr, target_w=FRAME_WIDTH, target_h=FRAME_HEIGHT):
    """Resize an image to 640x480 while preserving natural 4:3 facial aspect ratio."""
    h, w = bgr.shape[:2]
    target_ratio = target_w / float(target_h)
    curr_ratio = w / float(h)
    if abs(curr_ratio - target_ratio) < 0.02:
        return cv2.resize(bgr, (target_w, target_h))
    if curr_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x1 = (w - new_w) // 2
        cropped = bgr[:, x1:x1 + new_w]
    else:
        new_h = int(w / target_ratio)
        y1 = (h - new_h) // 2
        cropped = bgr[y1:y1 + new_h, :]
    return cv2.resize(cropped, (target_w, target_h))


def get_client_reference_portrait(client_info, size=(158, 168)):
    """Load and cache any matched database client's reference picture for dashboard display."""
    if not client_info:
        placeholder = np.full((size[1], size[0], 3), (28, 32, 42), dtype=np.uint8)
        cv2.putText(placeholder, "NO DB", (36, size[1] // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 130, 150), 2)
        cv2.putText(placeholder, "MATCH", (34, size[1] // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 130, 150), 2)
        return placeholder

    uid = client_info.get("id")
    cache_key = (uid, size[0], size[1])
    if uid is not None and cache_key in _cached_portrait_by_uid:
        return _cached_portrait_by_uid[cache_key].copy()

    candidates = []
    if client_info.get("portrait_path"):
        candidates.append(client_info["portrait_path"])
    if uid is not None and uid in known_client_records:
        db_p = known_client_records[uid].get("portrait_path")
        if db_p:
            candidates.append(db_p)
        imgs_dir = known_client_records[uid].get("images_dir")
        if imgs_dir and os.path.isdir(imgs_dir):
            thumb_p = os.path.join(imgs_dir, "_portrait_thumb.jpg")
            if os.path.exists(thumb_p):
                candidates.append(thumb_p)
            for fn in sorted(os.listdir(imgs_dir)):
                if fn.lower().endswith(SUPPORTED_IMAGE_EXTS):
                    candidates.append(os.path.join(imgs_dir, fn))
                    break

    if client_info.get("name") == OWNER_NAME:
        candidates.extend([
            os.path.join(USERS_FOLDER, "Shahzad_Sadruddin.jpg"),
            os.path.join(SHAHZAD_IMAGES_FOLDER, "IMG_0321.HEIC"),
            os.path.join(SHAHZAD_IMAGES_FOLDER, "COLOR_POP.jpg"),
        ])

    for path in candidates:
        if path and os.path.exists(path):
            try:
                bgr = load_image_any_format(path)
                if bgr is not None and bgr.size > 0:
                    resized = cv2.resize(bgr, size)
                    if uid is not None:
                        _cached_portrait_by_uid[cache_key] = resized.copy()
                    return resized
            except Exception:
                pass

    placeholder = np.full((size[1], size[0], 3), (36, 44, 56), dtype=np.uint8)
    short_label = str(client_info.get("name", "CLIENT"))[:12].upper()
    cv2.putText(placeholder, short_label, (12, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 2)
    return placeholder


def get_shahzad_reference_portrait(size=(158, 168)):
    """Backward-compatible helper returning Shahzad's portrait if present."""
    return get_client_reference_portrait({"id": 1, "name": OWNER_NAME}, size=size)


def _draw_corner_box(img, pt1, pt2, color, thickness=3, corner_len=20):
    """Draw a modern HUD bounding box with reinforced corners."""
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, thickness - 1))
    for cx, cy, dx, dy in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(img, (cx, cy), (cx + dx * corner_len, cy), color, thickness + 2)
        cv2.line(img, (cx, cy), (cx, cy + dy * corner_len), color, thickness + 2)


def render_dashboard_frame(camera_frame, detections_info):
    """Compose the full 1200x680 Multi-Client Biometric Security Dashboard:
    - Left: 640x480 camera view with GREEN box for any verified DB client or RED box for Unknown.
    - Right:
        * Current camera face framed in GREEN (matched) or RED (unmatched/unknown)
        * Matched person's stored database portrait framed in GREEN (or RED No-Match)
        * Verified Database Client Record Card showing Name, ID Type & ID#, and DOB
        * ML Ensemble confidence bar, AES-256/OpenSSH status, and HMAC-signed logs.
    """
    sec = get_security_manager()
    canvas = np.full((DASHBOARD_HEIGHT, DASHBOARD_WIDTH, 3), (22, 26, 34), dtype=np.uint8)

    matched_dets = [d for d in detections_info if d["is_match"]]
    matched_any = len(matched_dets) > 0
    has_unknown = any(not d["is_match"] for d in detections_info)
    best_matched = max(matched_dets, key=lambda d: d["confidence"]) if matched_any else None
    best_detection = (
        best_matched
        if best_matched is not None
        else (max(detections_info, key=lambda d: d["confidence"]) if detections_info else None)
    )
    matched_client = best_matched.get("client") if best_matched else None

    GREEN = (40, 220, 75)
    RED = (45, 45, 235)
    AMBER = (40, 185, 245)
    WHITE = (245, 245, 245)
    MUTED = (168, 178, 194)
    PANEL_BG = (32, 38, 50)

    status_color = GREEN if matched_any else RED

    # 1. Top Header Bar + Clickable [STOP / EXIT] Button
    cv2.rectangle(canvas, (0, 0), (DASHBOARD_WIDTH, 66), (16, 20, 28), -1)
    cv2.line(canvas, (0, 66), (DASHBOARD_WIDTH, 66), status_color, 3)
    cv2.putText(
        canvas,
        "MULTI-CLIENT BIOMETRIC FACE RECOGNITION & ML VERIFICATION DASHBOARD",
        (20, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        WHITE,
        2,
    )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    enrolled_cnt = len(known_client_records)
    cv2.putText(
        canvas,
        f"DB Clients: {enrolled_cnt}  |  Camera: {CAMERA_MODEL_NAME}  |  SSH: {sec.ssh_fingerprint[:24]}...  |  {now_str}",
        (20, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        MUTED,
        1,
    )
    bx1, by1, bx2, by2 = STOP_BTN_RECT
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (40, 40, 210), -1)
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), WHITE, 1)
    cv2.putText(
        canvas,
        "STOP / EXIT [Q]",
        (bx1 + 14, by1 + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        WHITE,
        2,
    )

    # 2. Left Panel: Camera Feed (640x480) placed at (20, 82)
    cam_disp = cv2.resize(camera_frame, (FRAME_WIDTH, FRAME_HEIGHT)).copy()
    for det in detections_info:
        x1, y1, x2, y2 = det["box"]
        box_color = GREEN if det["is_match"] else RED
        _draw_corner_box(cam_disp, (x1, y1), (x2, y2), box_color, thickness=3, corner_len=18)

        if det["is_match"]:
            c_rec = det.get("client") or {}
            id_short = str(c_rec.get("id_number", ""))[:14]
            label_text = f"{det['name'].upper()[:20]} | ID:{id_short} ({det['confidence'] * 100:.1f}%)"
        else:
            label_text = f"UNKNOWN - NOT IN DB ({det['confidence'] * 100:.1f}%)"

        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        lbl_x1 = max(0, min(x1, FRAME_WIDTH - tw - 12))
        lbl_y1 = max(0, y1 - th - 14)
        cv2.rectangle(cam_disp, (lbl_x1, lbl_y1), (min(FRAME_WIDTH - 1, lbl_x1 + tw + 12), y1), box_color, -1)
        cv2.putText(
            cam_disp,
            label_text,
            (lbl_x1 + 6, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (15, 15, 15) if det["is_match"] else WHITE,
            2,
        )

    # Frame border around camera feed (GREEN when matched, RED otherwise)
    cv2.rectangle(canvas, (17, 79), (20 + FRAME_WIDTH + 3, 82 + FRAME_HEIGHT + 3), status_color, 3)
    canvas[82:82 + FRAME_HEIGHT, 20:20 + FRAME_WIDTH] = cam_disp

    # Camera footer bar
    cv2.rectangle(canvas, (20, 574), (20 + FRAME_WIDTH, 664), PANEL_BG, -1)
    cv2.putText(
        canvas,
        f"Camera: {CAMERA_MODEL_NAME} (640x480)  |  'q' Quit  |  't' Retrain ML",
        (30, 598),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        WHITE,
        1,
    )
    door_open = matched_any or (time.time() < door_unlocked_until)
    relay_txt = "GPIO PIN 18 DOOR RELAY: UNLOCKED [GREEN]" if door_open else "GPIO PIN 18 DOOR RELAY: LOCKED [RED]"
    cv2.putText(
        canvas,
        relay_txt,
        (32, 625),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        GREEN if door_open else RED,
        2,
    )
    cv2.putText(
        canvas,
        f"Web Dashboard & Client CRUD UI: http://127.0.0.1:{WEB_DASHBOARD_PORT}",
        (32, 650),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        AMBER,
        1,
    )

    # 3. Right Panel: Multi-Client Verification & Database Record Dashboard (x=680..1182)
    rx1, ry1, rx2, ry2 = 680, 82, 1182, 664
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), PANEL_BG, -1)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), status_color, 2)

    # Status Banner at top of Right Panel
    cv2.rectangle(canvas, (rx1 + 12, ry1 + 10), (rx2 - 12, ry1 + 68), status_color, -1)
    if matched_any and matched_client:
        banner_title = "VERIFIED IN DATABASE [GREEN]"
        banner_sub = f"{matched_client['name'][:26]}  |  {matched_client['id_type']}: {matched_client['id_number']}"
    elif has_unknown:
        banner_title = "ACCESS DENIED - UNKNOWN [RED]"
        banner_sub = "Unrecognized Face - Not Found in Client Database"
    else:
        banner_title = "STANDBY - NO MATCH [RED]"
        banner_sub = f"Awaiting Registered Client ({enrolled_cnt} Enrolled in DB)"

    cv2.putText(
        canvas,
        banner_title,
        (rx1 + 22, ry1 + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (15, 15, 15) if matched_any else WHITE,
        2,
    )
    cv2.putText(
        canvas,
        banner_sub[:54],
        (rx1 + 22, ry1 + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (20, 20, 20) if matched_any else WHITE,
        1,
    )

    # 4. Side-by-Side Comparison: Current Camera Image (GREEN/RED) vs Database Person Image
    ref_w, ref_h = 158, 168
    img_y = ry1 + 80

    # Left Box: Current Camera Face Image (GREEN if matched, RED if unknown/idle)
    cur_x = rx1 + 36
    if best_detection is not None and best_detection.get("crop_bgr") is not None:
        live_crop = cv2.resize(best_detection["crop_bgr"], (ref_w, ref_h))
    else:
        live_crop = np.full((ref_h, ref_w, 3), (24, 28, 36), dtype=np.uint8)
        cv2.putText(live_crop, "AWAITING", (32, ref_h // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.56, MUTED, 1)
        cv2.putText(live_crop, "CAMERA", (40, ref_h // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.56, MUTED, 1)

    canvas[img_y:img_y + ref_h, cur_x:cur_x + ref_w] = live_crop
    _draw_corner_box(
        canvas,
        (cur_x - 4, img_y - 4),
        (cur_x + ref_w + 4, img_y + ref_h + 4),
        status_color,
        thickness=4,
        corner_len=18,
    )
    cv2.rectangle(canvas, (cur_x - 4, img_y + ref_h + 6), (cur_x + ref_w + 4, img_y + ref_h + 30), status_color, -1)
    cv2.putText(
        canvas,
        "CURRENT IMG [GREEN]" if matched_any else "CURRENT IMG [RED]",
        (cur_x + 4, img_y + ref_h + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (15, 15, 15) if matched_any else WHITE,
        2,
    )

    # Center Match / No-Match Indicator between Current Image and Database Image
    mid_x = rx1 + 251
    mid_y = img_y + ref_h // 2
    cv2.circle(canvas, (mid_x, mid_y), 22, status_color, -1)
    cv2.putText(
        canvas,
        "OK" if matched_any else "NO",
        (mid_x - 14, mid_y + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (15, 15, 15) if matched_any else WHITE,
        2,
    )

    # Right Box: Person's Image in Database (GREEN when matched, RED No-Match otherwise)
    db_x = rx1 + 308
    db_img = get_client_reference_portrait(matched_client if matched_any else None, size=(ref_w, ref_h))
    canvas[img_y:img_y + ref_h, db_x:db_x + ref_w] = db_img
    _draw_corner_box(
        canvas,
        (db_x - 4, img_y - 4),
        (db_x + ref_w + 4, img_y + ref_h + 4),
        status_color,
        thickness=4,
        corner_len=18,
    )
    cv2.rectangle(canvas, (db_x - 4, img_y + ref_h + 6), (db_x + ref_w + 4, img_y + ref_h + 30), status_color, -1)
    cv2.putText(
        canvas,
        "DB PERSON [MATCH]" if matched_any else "DB RECORD [NONE]",
        (db_x + 6, img_y + ref_h + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (15, 15, 15) if matched_any else WHITE,
        2,
    )

    # 5. Verified Database Person Profile Card (Name, Government/University ID#, DOB)
    card_x1, card_y1 = rx1 + 20, ry1 + 286
    card_x2, card_y2 = rx2 - 20, ry1 + 382
    cv2.rectangle(canvas, (card_x1, card_y1), (card_x2, card_y2), (22, 27, 36), -1)
    cv2.rectangle(canvas, (card_x1, card_y1), (card_x2, card_y2), status_color, 1)
    cv2.rectangle(canvas, (card_x1, card_y1), (card_x1 + 6, card_y2), status_color, -1)

    if matched_any and matched_client:
        c_name = str(matched_client.get("name", "N/A"))[:34]
        c_id_type = str(matched_client.get("id_type", "ID"))[:22]
        c_id_num = str(matched_client.get("id_number", "N/A"))[:22]
        c_dob = str(matched_client.get("dob", "Not Specified"))[:18]
        c_role = str(matched_client.get("role", "CLIENT"))[:14]

        cv2.putText(
            canvas,
            f"DATABASE CLIENT RECORD (ID #{matched_client.get('id', '-')}) - VERIFIED",
            (card_x1 + 16, card_y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            GREEN,
            2,
        )
        cv2.putText(
            canvas,
            f"Name : {c_name}",
            (card_x1 + 16, card_y1 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            WHITE,
            2,
        )
        cv2.putText(
            canvas,
            f"{c_id_type} : {c_id_num}",
            (card_x1 + 16, card_y1 + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            AMBER,
            1,
        )
        cv2.putText(
            canvas,
            f"DOB  : {c_dob}     |     Role: {c_role}",
            (card_x1 + 16, card_y1 + 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            WHITE,
            1,
        )
    else:
        cv2.putText(
            canvas,
            "DATABASE CLIENT RECORD - UNVERIFIED / NO MATCH",
            (card_x1 + 16, card_y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            RED,
            2,
        )
        cv2.putText(
            canvas,
            "Name : UNKNOWN (Person Not Registered in Database)" if has_unknown else "Name : Awaiting Face in Camera...",
            (card_x1 + 16, card_y1 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            WHITE if has_unknown else MUTED,
            1,
        )
        cv2.putText(
            canvas,
            "ID # : N/A",
            (card_x1 + 16, card_y1 + 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            MUTED,
            1,
        )
        cv2.putText(
            canvas,
            f"DOB  : N/A     |     Enrolled DB Clients: {enrolled_cnt}",
            (card_x1 + 16, card_y1 + 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            MUTED,
            1,
        )

    # 6. ML Confidence Bar & Security Strip
    conf_val = float(best_detection["confidence"]) if best_detection else 0.0
    metrics = best_detection.get("metrics", {}) if best_detection else {}
    bar_x, bar_y, bar_w, bar_h = rx1 + 20, ry1 + 406, rx2 - rx1 - 40, 18
    cv2.putText(
        canvas,
        f"ML Verification Score: {conf_val * 100:.1f}%   "
        f"(Cosine: {metrics.get('cosine_similarity', 0.0):.2f} | Ensemble Prob: {metrics.get('ml_probability', 0.0):.2f})",
        (bar_x, bar_y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        WHITE,
        1,
    )
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (18, 22, 28), -1)
    fill_w = int(bar_w * max(0.0, min(1.0, conf_val)))
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), status_color, -1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), MUTED, 1)

    sec_y = ry1 + 432
    cv2.rectangle(canvas, (bar_x, sec_y), (bar_x + bar_w, sec_y + 44), (22, 28, 38), -1)
    cv2.putText(
        canvas,
        "CRYPTO: AES-256-GCM DB | OpenSSH Ed25519 | HMAC-SHA256 Audit",
        (bar_x + 8, sec_y + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        AMBER,
        1,
    )
    cv2.putText(
        canvas,
        f"SSH FP: {sec.ssh_fingerprint[:46]}",
        (bar_x + 8, sec_y + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        MUTED,
        1,
    )

    # 7. Recent Encrypted Access Logs Table
    log_y = ry1 + 494
    cv2.putText(
        canvas,
        "RECENT ENCRYPTED ACCESS & CRUD LOGS (SQLite + HMAC):",
        (bar_x, log_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        WHITE,
        1,
    )
    logs = get_recent_access_logs(limit=4)
    for idx, (uname, ts, st, cf) in enumerate(logs):
        row_y = log_y + 18 + idx * 17
        is_positive_log = st in ("GRANTED", "ENROLLED", "UPDATED")
        c_row = GREEN if is_positive_log else RED
        short_ts = str(ts)[-8:] if ts else ""
        cv2.putText(
            canvas,
            f"[{short_ts}] {str(uname)[:20]:<20} -> {str(st):<8} ({float(cf or 0.0) * 100:5.1f}%)",
            (bar_x + 4, row_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            c_row,
            1,
        )

    return canvas


def analyze_frame(frame):
    """Detect all faces in a frame and verify each against all ML-trained database clients."""
    engine = get_vision_engine()
    faces = engine.detect_faces(frame)
    fh, fw = frame.shape[:2]
    detections = []

    for face_row in faces:
        x, y, w, h = [int(v) for v in face_row[:4]]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw - 1, x + w), min(fh - 1, y + h)
        if x2 <= x1 or y2 <= y1:
            continue

        feat, gray_crop, aligned_bgr = engine.extract_embedding_and_crop(frame, face_row)
        name, conf, is_match, metrics = engine.predict_identity(feat, gray_crop)
        client_rec = metrics.get("client")
        detections.append({
            "box": (x1, y1, x2, y2),
            "name": name,
            "confidence": conf,
            "is_match": is_match,
            "crop_bgr": aligned_bgr,
            "metrics": metrics,
            "client": client_rec,
        })
    return detections


# ==========================================
# CAMERA & RECOGNITION THREADS
# ==========================================

def capture_thread():
    camera = open_logitech_c270_camera()
    if camera is None:
        print(
            f"[Camera Notice] {CAMERA_MODEL_NAME} not detected on USB; "
            "using simulation stream across client images..."
        )
        sim_frames = _load_simulation_frames()
        idx = 0
        while running and not stop_event.is_set():
            if not frame_queue.full() and sim_frames:
                frame_queue.put(sim_frames[idx % len(sim_frames)].copy())
                idx += 1
            stop_event.wait(0.18)
        return

    try:
        while running and not stop_event.is_set():
            success, frame = camera.read()
            if not success or frame is None:
                stop_event.wait(0.03)
                continue
            if not frame_queue.full():
                frame_queue.put(frame)
            else:
                stop_event.wait(0.01)
    finally:
        camera.release()


def _get_sample_frame_for_client(client):
    """Return a 640x480 BGR test frame representing an enrolled database client."""
    if not client:
        return None
    candidates = []
    imgs_dir = client.get("images_dir", "")
    if imgs_dir and os.path.isdir(imgs_dir):
        if os.path.abspath(imgs_dir) == os.path.abspath(SHAHZAD_IMAGES_FOLDER):
            for fn in ("IMG_0318.HEIC", "COLOR_POP.jpg", "IMG_0321.HEIC"):
                p = os.path.join(SHAHZAD_IMAGES_FOLDER, fn)
                if os.path.exists(p):
                    candidates.append(p)
        else:
            for fn in sorted(os.listdir(imgs_dir)):
                if fn.lower().endswith(SUPPORTED_IMAGE_EXTS) and not fn.startswith("_portrait_thumb"):
                    candidates.append(os.path.join(imgs_dir, fn))
    if client.get("portrait_path") and os.path.exists(client["portrait_path"]):
        candidates.append(client["portrait_path"])

    for p in candidates:
        try:
            bgr = load_image_any_format(p)
            if bgr is not None and bgr.size > 0:
                return resize_to_camera_aspect(bgr, FRAME_WIDTH, FRAME_HEIGHT)
        except Exception:
            pass
    return None


def _load_simulation_frames():
    """Load real frames across all registered database clients plus unknown/group frames
    for camera-free simulation mode."""
    frames = []
    for client in get_all_clients():
        frm = _get_sample_frame_for_client(client)
        if frm is not None:
            frames.append(frm)

    sample_files = ["IMG_0318.HEIC", "IMG_0304.JPG", "IMG_0344.HEIC"]
    for fname in sample_files:
        fpath = os.path.join(SHAHZAD_IMAGES_FOLDER, fname)
        if os.path.exists(fpath):
            try:
                bgr = load_image_any_format(fpath)
                if bgr is not None:
                    frames.append(resize_to_camera_aspect(bgr, FRAME_WIDTH, FRAME_HEIGHT))
            except Exception:
                pass
    if not frames:
        frames.append(np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (35, 38, 48), dtype=np.uint8))
    return frames


# ==========================================
# LIVE STATE, AUTO-WATCHER & WEB DASHBOARD SERVER (WITH CLIENT CRUD)
# ==========================================

_dashboard_lock = threading.Lock()
_latest_dashboard_jpg = None
_latest_dashboard_bgr = None
_latest_status_dict = {
    "mode": "live",
    "matched": False,
    "identity": "AWAITING FACE",
    "matched_client": None,
    "confidence": 0.0,
    "cosine_similarity": 0.0,
    "ml_probability": 0.0,
    "door_unlocked": False,
    "enrolled_users": [],
    "positive_samples": 0,
    "updated_at": "",
}
_override_mode = "live"  # "live", "match_demo", "unknown_demo", "custom_frame"
_custom_test_frame = None


def _get_demo_frames(target_client_id=None):
    """Prepare a positive frame (for any enrolled DB client -> GREEN) and a negative
    frame (unregistered person -> RED)."""
    clients = get_all_clients()
    chosen_client = None
    if target_client_id is not None:
        chosen_client = get_client_by_id(target_client_id)
    if chosen_client is None:
        for c in clients:
            if c.get("has_biometrics") or c.get("image_count", 0) > 0:
                chosen_client = c
                break

    pos_frame = _get_sample_frame_for_client(chosen_client)
    if pos_frame is None:
        fallback_p = os.path.join(SHAHZAD_IMAGES_FOLDER, "IMG_0318.HEIC")
        if os.path.exists(fallback_p):
            pos_frame = resize_to_camera_aspect(load_image_any_format(fallback_p), FRAME_WIDTH, FRAME_HEIGHT)
        else:
            pos_frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (35, 40, 50), dtype=np.uint8)

    neg_frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (35, 35, 42), dtype=np.uint8)
    group_path = os.path.join(SHAHZAD_IMAGES_FOLDER, "IMG_0304.JPG")
    if os.path.exists(group_path):
        engine = get_vision_engine()
        bgr_group = load_image_any_format(group_path)
        faces_group = engine.detect_faces(bgr_group)
        for f_row in faces_group:
            feat, gray_crop, _ = engine.extract_embedding_and_crop(bgr_group, f_row)
            _, _, is_match, _ = engine.predict_identity(feat, gray_crop)
            if not is_match:
                x, y, w, h = [int(v) for v in f_row[:4]]
                pad_w, pad_h = int(w * 1.6), int(h * 1.2)
                cx, cy = x + w // 2, y + h // 2
                x1, y1 = max(0, cx - pad_w), max(0, cy - pad_h)
                x2, y2 = min(bgr_group.shape[1], cx + pad_w), min(bgr_group.shape[0], cy + pad_h)
                neg_frame = resize_to_camera_aspect(bgr_group[y1:y2, x1:x2], FRAME_WIDTH, FRAME_HEIGHT)
                break
    return pos_frame, neg_frame


def folder_watcher_thread():
    """Continuously watch client image directories so newly added/modified pictures
    automatically re-train the multi-client ML model and sync `face_system.db`."""
    global _last_trained_signature
    while running and not stop_event.is_set():
        if stop_event.wait(2.5):
            break
        try:
            curr_sig = _get_folders_signature()
            if _last_trained_signature is not None and curr_sig != _last_trained_signature:
                print("\n[Auto-Sync] Detected image update in client folders -> Re-training ML & syncing DB...")
                load_registered_users(auto_train=True)
                generate_dashboard_verification_previews(show_window=False, auto_train=False)
        except Exception as e:
            print(f"[Auto-Sync Warning] {e}")


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Multi-Client Biometric Face Recognition &amp; ML Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0f141c; color: #f0f4f8; font-family: 'Segoe UI', system-ui, sans-serif; padding: 14px; }
  .header { display: flex; justify-content: space-between; align-items: center; background: #18202c; padding: 12px 18px; border-radius: 8px; border-bottom: 3px solid #28dc4b; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }
  .header.denied { border-bottom-color: #eb2d2d; }
  .title { font-size: 18px; font-weight: 700; letter-spacing: 0.4px; }
  .subtitle { font-size: 12px; color: #9fb0c7; margin-top: 3px; }
  .badge { padding: 8px 16px; border-radius: 6px; font-weight: 800; font-size: 14px; }
  .badge.match { background: #28dc4b; color: #0b1116; }
  .badge.nomatch { background: #eb2d2d; color: #ffffff; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; background: #18202c; padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; align-items: center; }
  button, .file-btn { background: #263447; color: #fff; border: 1px solid #3c5270; padding: 7px 13px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12.5px; transition: 0.15s; }
  button:hover, .file-btn:hover { background: #344863; }
  button.btn-green { background: #1f7a34; border-color: #28dc4b; }
  button.btn-red { background: #8a2020; border-color: #eb2d2d; }
  button.btn-blue { background: #1c5ca6; border-color: #4da3ff; }
  .main-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
  .stream-box { background: #151c26; border-radius: 8px; padding: 10px; text-align: center; border: 2px solid #2c3a4e; }
  .stream-box.match { border-color: #28dc4b; }
  .stream-box.nomatch { border-color: #eb2d2d; }
  .stream-box img { width: 100%; max-width: 1180px; height: auto; border-radius: 6px; display: block; margin: 0 auto; }
  .crud-grid { display: grid; grid-template-columns: 380px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 960px) { .crud-grid { grid-template-columns: 1fr; } }
  .panel { background: #18202c; border-radius: 8px; padding: 14px; border: 1px solid #2c3a4e; }
  .panel h3 { font-size: 15px; margin-bottom: 10px; color: #74c0fc; }
  .form-row { margin-bottom: 9px; }
  .form-row label { display: block; font-size: 12px; color: #adc0d8; margin-bottom: 3px; }
  .form-row input, .form-row select { width: 100%; padding: 7px 9px; border-radius: 5px; border: 1px solid #3c5270; background: #0f141c; color: #fff; font-size: 13px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 8px; border-bottom: 1px solid #263447; text-align: left; vertical-align: middle; }
  th { color: #9fb0c7; font-weight: 700; background: #131a24; }
  .thumb { width: 44px; height: 48px; object-fit: cover; border-radius: 5px; border: 2px solid #3c5270; }
  .previews { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .preview-card { background: #151c26; border-radius: 8px; padding: 10px; text-align: center; }
  .preview-card.green { border: 2px solid #28dc4b; }
  .preview-card.red { border: 2px solid #eb2d2d; }
  .preview-card h4 { margin-bottom: 6px; font-size: 13px; }
  .preview-card img { width: 100%; border-radius: 4px; }
  #msg { font-size: 12.5px; color: #63e6be; margin-left: auto; font-weight: 600; }
</style>
</head>
<body>
  <div id="hdr" class="header">
    <div>
      <div class="title">MULTI-CLIENT BIOMETRIC FACE RECOGNITION &amp; ML VERIFICATION DASHBOARD</div>
      <div class="subtitle" id="sub">AES-256-GCM Encrypted SQLite DB | OpenSSH Ed25519 Signed | Multi-Client ML Ensemble</div>
    </div>
    <div id="statusBadge" class="badge nomatch">INITIALIZING...</div>
  </div>

  <div class="controls">
    <button class="btn-blue" onclick="setMode('live')">&#127909; Live Camera Stream</button>
    <button class="btn-green" onclick="setMode('match_demo')">&#9989; Demo Verified Match [GREEN]</button>
    <button class="btn-red" onclick="setMode('unknown_demo')">&#10060; Demo Unknown Face [RED]</button>
    <button onclick="retrainNow()">&#128260; Train / Rebuild ML Now</button>
    <label class="file-btn">
      &#128247; Verify Any Image vs DB
      <input type="file" accept="image/*" style="display:none" onchange="uploadTestPic(this)">
    </label>
    <button class="btn-red" onclick="stopLiveApp()">&#9209; Stop Camera &amp; Exit to Menu</button>
    <span id="msg"></span>
  </div>

  <div class="main-grid">
    <div id="streamWrap" class="stream-box">
      <img id="liveImg" src="/frame.jpg" alt="Live Multi-Client Face Recognition Dashboard">
    </div>

    <div class="crud-grid">
      <div class="panel">
        <h3 id="formTitle">&#10133; Add New Client Record</h3>
        <input type="hidden" id="editClientId" value="">
        <div class="form-row">
          <label>Client Full Name *</label>
          <input type="text" id="cName" placeholder="e.g. Jane Doe">
        </div>
        <div class="form-row">
          <label>Date of Birth (DOB) *</label>
          <input type="text" id="cDob" placeholder="YYYY-MM-DD (e.g. 1999-05-14)">
        </div>
        <div class="form-row">
          <label>ID Type *</label>
          <select id="cIdType">
            <option value="Government Issued ID">Government Issued ID</option>
            <option value="University ID">University ID</option>
          </select>
        </div>
        <div class="form-row">
          <label>Government ID# or University ID# *</label>
          <input type="text" id="cIdNum" placeholder="e.g. DL-9841205 or 2518306">
        </div>
        <div class="form-row">
          <label>Role</label>
          <input type="text" id="cRole" value="CLIENT" placeholder="CLIENT / STUDENT / STAFF">
        </div>
        <div class="form-row">
          <label>Face Images (Select 1 or multiple photos)</label>
          <input type="file" id="cPhotos" accept="image/*" multiple>
        </div>
        <div class="form-row" id="replaceRow" style="display:none">
          <label><input type="checkbox" id="cReplace" style="width:auto"> Replace existing photos with new uploads</label>
        </div>
        <div style="display:flex; gap:8px; margin-top:10px;">
          <button class="btn-green" onclick="submitClientForm()" id="saveBtn">Save Client &amp; Train ML</button>
          <button onclick="resetClientForm()" id="cancelEditBtn" style="display:none">Cancel Edit</button>
        </div>
      </div>

      <div class="panel">
        <h3>&#128451; Registered Clients in Database (Add / Edit / Delete / Verify)</h3>
        <table>
          <thead>
            <tr>
              <th>DB Photo</th>
              <th>ID</th>
              <th>Name</th>
              <th>DOB</th>
              <th>Government / University ID</th>
              <th>Images</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="clientsBody">
            <tr><td colspan="7">Loading client records...</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="previews">
      <div class="preview-card green">
        <h4 style="color:#28dc4b">&#9989; VERIFIED CLIENT MATCH PREVIEW (GREEN)</h4>
        <img id="greenPreview" src="/preview_green.jpg" alt="Matched Green Dashboard">
      </div>
      <div class="preview-card red">
        <h4 style="color:#ff5c5c">&#10060; UNKNOWN PERSON PREVIEW (RED - NOT IN DB)</h4>
        <img id="redPreview" src="/preview_red.jpg" alt="Unknown Red Dashboard">
      </div>
    </div>
  </div>

<script>
let cachedClients = [];

function refreshFrame() {
  const img = document.getElementById('liveImg');
  img.src = '/frame.jpg?t=' + Date.now();
}
setInterval(refreshFrame, 240);

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const badge = document.getElementById('statusBadge');
    const hdr = document.getElementById('hdr');
    const wrap = document.getElementById('streamWrap');
    if (s.matched && s.matched_client) {
      const c = s.matched_client;
      badge.className = 'badge match';
      badge.textContent = 'VERIFIED [GREEN]: ' + c.name + ' | ' + c.id_type + ': ' + c.id_number + ' | DOB: ' + c.dob + ' (' + (s.confidence * 100).toFixed(1) + '%)';
      hdr.className = 'header';
      wrap.className = 'stream-box match';
    } else if (s.matched) {
      badge.className = 'badge match';
      badge.textContent = 'VERIFIED [GREEN]: ' + s.identity + ' (' + (s.confidence * 100).toFixed(1) + '%)';
      hdr.className = 'header';
      wrap.className = 'stream-box match';
    } else {
      badge.className = 'badge nomatch';
      badge.textContent = 'UNVERIFIED [RED]: ' + s.identity + ' (' + (s.confidence * 100).toFixed(1) + '%)';
      hdr.className = 'header denied';
      wrap.className = 'stream-box nomatch';
    }
    document.getElementById('sub').textContent =
      'Mode: ' + s.mode.toUpperCase() + ' | Enrolled Clients (' + s.enrolled_users.length + '): ' + (s.enrolled_users.join(', ') || 'None') +
      ' | ML Samples: ' + s.positive_samples + ' | Door Relay: ' + (s.door_unlocked ? 'UNLOCKED [GREEN]' : 'LOCKED [RED]');
  } catch (e) {}
}
setInterval(pollStatus, 600);

async function loadClients() {
  try {
    const r = await fetch('/api/clients');
    const d = await r.json();
    cachedClients = d.clients || [];
    const tbody = document.getElementById('clientsBody');
    if (!cachedClients.length) {
      tbody.innerHTML = '<tr><td colspan="7">No clients registered. Use the form on the left to add a client.</td></tr>';
      return;
    }
    tbody.innerHTML = cachedClients.map(c => `
      <tr>
        <td><img class="thumb" src="/api/client_photo?id=${c.id}&t=${Date.now()}" alt="Photo"></td>
        <td>#${c.id}</td>
        <td><strong>${escapeHtml(c.name)}</strong><br><small style="color:#8da2bd">${escapeHtml(c.role)}</small></td>
        <td>${escapeHtml(c.dob)}</td>
        <td><small style="color:#8da2bd">${escapeHtml(c.id_type)}</small><br><strong>${escapeHtml(c.id_number)}</strong></td>
        <td>${c.image_count} ${c.has_biometrics ? '&#9989;' : '&#9888;'}</td>
        <td style="display:flex; gap:5px; flex-wrap:wrap;">
          <button class="btn-green" onclick="previewClient(${c.id})">Verify</button>
          <button onclick="startEditClient(${c.id})">Edit</button>
          <button class="btn-red" onclick="deleteClient(${c.id})">Delete</button>
        </td>
      </tr>
    `).join('');
  } catch (e) {}
}
loadClients();

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

function startEditClient(id) {
  const c = cachedClients.find(x => x.id === id);
  if (!c) return;
  document.getElementById('editClientId').value = c.id;
  document.getElementById('cName').value = c.name;
  document.getElementById('cDob').value = c.dob;
  document.getElementById('cIdType').value = (c.id_type === 'University ID') ? 'University ID' : 'Government Issued ID';
  document.getElementById('cIdNum').value = c.id_number;
  document.getElementById('cRole').value = c.role || 'CLIENT';
  document.getElementById('formTitle').textContent = 'Edit Client #' + c.id + ' (' + c.name + ')';
  document.getElementById('saveBtn').textContent = 'Update Client & Train ML';
  document.getElementById('cancelEditBtn').style.display = 'inline-block';
  document.getElementById('replaceRow').style.display = 'block';
}

function resetClientForm() {
  document.getElementById('editClientId').value = '';
  document.getElementById('cName').value = '';
  document.getElementById('cDob').value = '';
  document.getElementById('cIdType').value = 'Government Issued ID';
  document.getElementById('cIdNum').value = '';
  document.getElementById('cRole').value = 'CLIENT';
  document.getElementById('cPhotos').value = '';
  document.getElementById('cReplace').checked = false;
  document.getElementById('formTitle').textContent = '+ Add New Client Record';
  document.getElementById('saveBtn').textContent = 'Save Client & Train ML';
  document.getElementById('cancelEditBtn').style.display = 'none';
  document.getElementById('replaceRow').style.display = 'none';
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = String(reader.result || '');
      const idx = res.indexOf(',');
      resolve({ filename: file.name, data_b64: idx >= 0 ? res.slice(idx + 1) : res });
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function submitClientForm() {
  const editId = document.getElementById('editClientId').value;
  const name = document.getElementById('cName').value.trim();
  const dob = document.getElementById('cDob').value.trim() || 'Not Specified';
  const id_type = document.getElementById('cIdType').value;
  const id_number = document.getElementById('cIdNum').value.trim() || 'PENDING';
  const role = document.getElementById('cRole').value.trim() || 'CLIENT';
  const files = Array.from(document.getElementById('cPhotos').files || []);
  if (!name) {
    alert('Please enter Client Full Name.');
    return;
  }
  document.getElementById('msg').textContent = 'Uploading images, encrypting DB & training ML...';
  const images = [];
  for (const f of files) {
    images.push(await fileToBase64(f));
  }
  const url = editId ? '/api/clients/edit' : '/api/clients/add';
  const payload = {
    id: editId ? Number(editId) : undefined,
    name, dob, id_type, id_number, role,
    replace_images: document.getElementById('cReplace').checked,
    images
  };
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || (d.ok ? 'Saved!' : 'Error');
  if (d.ok) {
    resetClientForm();
    await loadClients();
    document.getElementById('greenPreview').src = '/preview_green.jpg?t=' + Date.now();
    document.getElementById('redPreview').src = '/preview_red.jpg?t=' + Date.now();
    refreshFrame();
    pollStatus();
  } else {
    alert(d.message || 'Operation failed');
  }
}

async function deleteClient(id) {
  const c = cachedClients.find(x => x.id === id);
  if (!confirm('Delete client "' + (c ? c.name : id) + '" from database and retrain ML?')) return;
  document.getElementById('msg').textContent = 'Deleting client & retraining ML...';
  const r = await fetch('/api/clients/delete', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ id })
  });
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || 'Client deleted.';
  await loadClients();
  refreshFrame();
  pollStatus();
}

async function previewClient(id) {
  document.getElementById('msg').textContent = 'Verifying client #' + id + ' on dashboard...';
  const r = await fetch('/api/clients/preview_match?id=' + encodeURIComponent(id), { method: 'POST' });
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || '';
  refreshFrame();
  pollStatus();
}

async function setMode(mode) {
  document.getElementById('msg').textContent = 'Switching mode to ' + mode + '...';
  await fetch('/api/mode?mode=' + encodeURIComponent(mode), {method: 'POST'});
  refreshFrame();
  pollStatus();
  document.getElementById('msg').textContent = 'Mode: ' + mode;
}

async function stopLiveApp() {
  document.getElementById('msg').textContent = 'Stopping camera & returning to Main Menu...';
  try {
    const r = await fetch('/api/stop', {method: 'POST'});
    const d = await r.json();
    document.getElementById('msg').textContent = d.message || 'Stopped!';
  } catch (e) {
    document.getElementById('msg').textContent = 'Live session stopped.';
  }
}
const _notifyFaceClose = () => {
  try { navigator.sendBeacon('/api/stop?source=window_close'); } catch (e) {}
  try { fetch('/api/stop?source=window_close', {method: 'POST', keepalive: true}); } catch (e) {}
};
window.addEventListener('pagehide', _notifyFaceClose);
window.addEventListener('beforeunload', _notifyFaceClose);

async function retrainNow() {
  document.getElementById('msg').textContent = 'Training multi-client ML models & syncing encrypted DB...';
  const r = await fetch('/api/retrain', {method: 'POST'});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || 'ML Retrained!';
  await loadClients();
  document.getElementById('greenPreview').src = '/preview_green.jpg?t=' + Date.now();
  document.getElementById('redPreview').src = '/preview_red.jpg?t=' + Date.now();
  refreshFrame();
}

async function uploadTestPic(input) {
  if (!input.files || !input.files[0]) return;
  const file = input.files[0];
  document.getElementById('msg').textContent = 'Verifying ' + file.name + ' against client DB...';
  const buf = await file.arrayBuffer();
  const r = await fetch('/api/test?filename=' + encodeURIComponent(file.name), {
    method: 'POST',
    body: buf
  });
  const d = await r.json();
  document.getElementById('msg').textContent = d.message || 'Done!';
  refreshFrame();
  pollStatus();
  input.value = '';
}
</script>
</body>
</html>
"""


_face_web_last_poll = [0.0]


class DashboardHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, status_code, data_dict):
        payload = json.dumps(data_dict).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        _face_web_last_poll[0] = time.monotonic()
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            body = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/frame.jpg":
            with _dashboard_lock:
                jpg_bytes = _latest_dashboard_jpg
            if jpg_bytes is None:
                green_path = os.path.join(BASE_DIR, "dashboard_match_green.jpg")
                if os.path.exists(green_path):
                    with open(green_path, "rb") as f:
                        jpg_bytes = f.read()
                else:
                    jpg_bytes = b""
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(jpg_bytes)))
            self.end_headers()
            self.wfile.write(jpg_bytes)
            return

        if path in ("/preview_green.jpg", "/preview_red.jpg"):
            fname = "dashboard_match_green.jpg" if "green" in path else "dashboard_unknown_red.jpg"
            fpath = os.path.join(BASE_DIR, fname)
            data = b""
            if os.path.exists(fpath):
                with open(fpath, "rb") as f:
                    data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/status":
            with _dashboard_lock:
                payload_dict = dict(_latest_status_dict)
            self._send_json(200, payload_dict)
            return

        if path == "/api/clients":
            self._send_json(200, {"ok": True, "clients": get_all_clients()})
            return

        if path == "/api/client_photo":
            try:
                cid = int(qs.get("id", ["0"])[0])
            except ValueError:
                cid = 0
            client = get_client_by_id(cid)
            portrait_bgr = get_client_reference_portrait(client, size=(120, 136))
            ok_img, enc_img = cv2.imencode(".jpg", portrait_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            img_bytes = enc_img.tobytes() if ok_img else b""
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(img_bytes)))
            self.end_headers()
            self.wfile.write(img_bytes)
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        global _override_mode, _custom_test_frame
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/mode":
            mode = qs.get("mode", ["live"])[0]
            if mode in ("live", "match_demo", "unknown_demo"):
                _override_mode = mode
            self._send_json(200, {"ok": True, "mode": _override_mode})
            return

        if path == "/api/stop":
            if qs.get("source", [""])[0] == "window_close":
                close_t = time.monotonic()
                def _deferred_face_close():
                    time.sleep(0.6)
                    if _face_web_last_poll[0] <= close_t:
                        request_stop("Window closed therefore operation closed.")
                threading.Thread(target=_deferred_face_close, daemon=True).start()
            else:
                request_stop("Window closed therefore operation closed.")
            self._send_json(200, {"ok": True, "message": "Live camera stopped. Returned to Main Menu."})
            return

        if path == "/api/retrain":
            load_registered_users(auto_train=True)
            generate_dashboard_verification_previews(show_window=False, auto_train=False)
            engine = get_vision_engine()
            n_pos = engine.ml_bundle["num_positive"] if engine.ml_bundle else 0
            self._send_json(200, {
                "ok": True,
                "message": f"Trained ML across {len(known_client_records)} client(s) ({n_pos} samples)!",
            })
            return

        if path == "/api/clients/preview_match":
            try:
                cid = int(qs.get("id", ["0"])[0])
            except ValueError:
                cid = 0
            client = get_client_by_id(cid)
            frm = _get_sample_frame_for_client(client)
            if client is None or frm is None:
                self._send_json(400, {"ok": False, "message": "Client has no enrolled image to preview yet."})
                return
            _custom_test_frame = frm
            _override_mode = "custom_frame"
            self._send_json(200, {"ok": True, "message": f"Showing live verification for {client['name']}"})
            return

        if path in ("/api/clients/add", "/api/clients/edit", "/api/clients/delete"):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"ok": False, "message": "Invalid JSON payload."})
                return

            tmp_files = []
            try:
                uploaded_imgs = body.get("images") or []
                for idx, item in enumerate(uploaded_imgs):
                    fname = os.path.basename(item.get("filename", f"upload_{idx}.jpg"))
                    safe_fn = "".join(c for c in fname if c.isalnum() or c in ("_", "-", ".")) or f"upload_{idx}.jpg"
                    raw_img = base64.b64decode(item.get("data_b64", ""))
                    tpath = os.path.join(MODELS_FOLDER, f"_webcrud_{os.getpid()}_{idx}_{safe_fn}")
                    with open(tpath, "wb") as tf:
                        tf.write(raw_img)
                    tmp_files.append(tpath)

                if path == "/api/clients/add":
                    res = add_client_record(
                        name=body.get("name", ""),
                        dob=body.get("dob", "Not Specified"),
                        id_type=body.get("id_type", "Government Issued ID"),
                        id_number=body.get("id_number", ""),
                        image_sources=tmp_files if tmp_files else None,
                        role=body.get("role", "CLIENT"),
                        auto_train=True,
                    )
                    generate_dashboard_verification_previews(show_window=False, auto_train=False)
                    c = res["client"]
                    self._send_json(200, {
                        "ok": True,
                        "client": c,
                        "message": f"Added client '{c['name']}' ({res['enrollment']['added']} face image(s)) & trained ML!",
                    })
                    return

                if path == "/api/clients/edit":
                    res = edit_client_record(
                        user_id=int(body.get("id", 0)),
                        name=body.get("name"),
                        dob=body.get("dob"),
                        id_type=body.get("id_type"),
                        id_number=body.get("id_number"),
                        role=body.get("role"),
                        new_image_sources=tmp_files if tmp_files else None,
                        replace_images=bool(body.get("replace_images", False)),
                        auto_train=True,
                    )
                    generate_dashboard_verification_previews(show_window=False, auto_train=False)
                    c = res["client"]
                    self._send_json(200, {
                        "ok": True,
                        "client": c,
                        "message": f"Updated client '{c['name']}' & retrained ML!",
                    })
                    return

                if path == "/api/clients/delete":
                    deleted = delete_client_record(int(body.get("id", 0)), remove_files=True, auto_train=True)
                    generate_dashboard_verification_previews(show_window=False, auto_train=False)
                    self._send_json(200, {
                        "ok": True,
                        "message": f"Deleted client '{deleted['name']}' & updated ML!",
                    })
                    return
            except Exception as exc:
                self._send_json(400, {"ok": False, "message": str(exc)})
                return
            finally:
                for tp in tmp_files:
                    try:
                        os.remove(tp)
                    except OSError:
                        pass

        if path in ("/api/test", "/api/enroll"):
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b""
            orig_name = os.path.basename(qs.get("filename", ["uploaded.jpg"])[0])
            safe_name = "".join(c for c in orig_name if c.isalnum() or c in ("_", "-", ".")) or "uploaded.jpg"

            tmp_path = os.path.join(MODELS_FOLDER, f"_tmp_{safe_name}")
            with open(tmp_path, "wb") as f:
                f.write(raw_bytes)
            bgr = load_image_any_format(tmp_path)

            if bgr is None:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                self._send_json(400, {"ok": False, "message": "Could not decode image"})
                return

            if path == "/api/enroll":
                clients = get_all_clients()
                if clients:
                    add_images_to_client(clients[0]["id"], [tmp_path], replace_existing=False, auto_train=True)
                else:
                    add_client_record(
                        name=os.path.splitext(safe_name)[0],
                        dob="Not Specified",
                        id_type="Government Issued ID",
                        id_number="PENDING",
                        image_sources=[tmp_path],
                        auto_train=True,
                    )
                generate_dashboard_verification_previews(show_window=False, auto_train=False)

            _custom_test_frame = resize_to_camera_aspect(bgr, FRAME_WIDTH, FRAME_HEIGHT)
            _override_mode = "custom_frame"
            dets = analyze_frame(_custom_test_frame)
            if dets and any(d["is_match"] for d in dets):
                m = [d for d in dets if d["is_match"]][0]
                mc = m.get("client") or {}
                msg = (
                    f"MATCHED [GREEN]: {m['name']} | {mc.get('id_type', 'ID')}: {mc.get('id_number', 'N/A')} "
                    f"| DOB: {mc.get('dob', 'N/A')} ({m['confidence'] * 100:.1f}%)"
                )
            else:
                msg = "NO MATCH [RED]: UNKNOWN - NOT IN CLIENT DATABASE"

            try:
                os.remove(tmp_path)
            except OSError:
                pass

            self._send_json(200, {"ok": True, "message": msg})
            return

        self.send_response(404)
        self.end_headers()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_web_dashboard_server(port=WEB_DASHBOARD_PORT):
    """Start the non-blocking HTTP Live Dashboard server on http://127.0.0.1:<port>."""
    try:
        server = ReusableThreadingHTTPServer(("0.0.0.0", port), DashboardHTTPHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"[Web Dashboard] Live Dashboard & Client CRUD UI running at: http://127.0.0.1:{port}")
        return server
    except Exception as e:
        print(f"[Web Dashboard Notice] Port {port} busy or unavailable: {e}")
        return None


def stop_web_dashboard_server(server):
    """Shut down the HTTP server cleanly without blocking on browser keep-alive sockets."""
    if server is None:
        return

    def _shutdown():
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass

    stopper = threading.Thread(target=_shutdown, daemon=True)
    stopper.start()
    stopper.join(timeout=1.0)


def _on_dashboard_mouse_click(event, x, y, flags, param):
    """Handle clicks on the on-screen [STOP / EXIT] button inside the OpenCV window."""
    if event == cv2.EVENT_LBUTTONDOWN:
        bx1, by1, bx2, by2 = STOP_BTN_RECT
        if bx1 <= x <= bx2 and by1 <= y <= by2:
            request_stop("Clicked [STOP / EXIT] button in dashboard window")


def recognition_thread():
    """Continuous frame verification loop: runs ML inference on incoming camera frames,
    renders the GREEN/RED multi-client dashboard, triggers GPIO unlock on verified DB match,
    and publishes rendered frames for both the Web Dashboard and the main-thread OpenCV HUD."""
    global running, _latest_dashboard_jpg, _latest_dashboard_bgr, _latest_status_dict

    last_unknown_time = 0.0
    last_grant_log_time = 0.0

    while running and not stop_event.is_set():
        if _override_mode == "match_demo":
            pos_demo_frame, _ = _get_demo_frames()
            frame = pos_demo_frame.copy()
            if stop_event.wait(0.08):
                break
        elif _override_mode == "unknown_demo":
            _, neg_demo_frame = _get_demo_frames()
            frame = neg_demo_frame.copy()
            if stop_event.wait(0.08):
                break
        elif _override_mode == "custom_frame" and _custom_test_frame is not None:
            frame = _custom_test_frame.copy()
            if stop_event.wait(0.08):
                break
        else:
            try:
                frame = frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue

        if not running or stop_event.is_set():
            break

        detections = analyze_frame(frame)

        now = time.time()
        for det in detections:
            if det["is_match"]:
                if now - last_grant_log_time > 3.0:
                    log_access(det["name"], "GRANTED", confidence=det["confidence"])
                    unlock_door()
                    last_grant_log_time = now
            else:
                if now - last_unknown_time > 10.0:
                    log_access("UNKNOWN", "DENIED", confidence=det["confidence"])
                    if _override_mode == "live":
                        save_unknown_face(frame)
                    last_unknown_time = now

        dashboard = render_dashboard_frame(frame, detections)

        ok_jpg, enc_jpg = cv2.imencode(".jpg", dashboard, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        matched_dets = [d for d in detections if d["is_match"]]
        matched_any = len(matched_dets) > 0
        best_det = (
            max(matched_dets, key=lambda d: d["confidence"])
            if matched_any
            else (max(detections, key=lambda d: d["confidence"]) if detections else None)
        )
        matched_client_json = None
        if matched_any and best_det and best_det.get("client"):
            mc = best_det["client"]
            matched_client_json = {
                "id": mc.get("id"),
                "name": mc.get("name"),
                "dob": mc.get("dob"),
                "id_type": mc.get("id_type"),
                "id_number": mc.get("id_number"),
                "role": mc.get("role"),
            }

        engine = get_vision_engine()
        with _dashboard_lock:
            _latest_dashboard_bgr = dashboard
            if ok_jpg:
                _latest_dashboard_jpg = enc_jpg.tobytes()
            _latest_status_dict = {
                "mode": _override_mode,
                "matched": matched_any,
                "identity": best_det["name"] if best_det else "NO FACE IN VIEW",
                "matched_client": matched_client_json,
                "confidence": round(float(best_det["confidence"]), 4) if best_det else 0.0,
                "cosine_similarity": best_det["metrics"].get("cosine_similarity", 0.0) if best_det else 0.0,
                "ml_probability": best_det["metrics"].get("ml_probability", 0.0) if best_det else 0.0,
                "door_unlocked": matched_any or (time.time() < door_unlocked_until),
                "enrolled_users": [rec["name"] for rec in known_client_records.values()],
                "positive_samples": engine.ml_bundle["num_positive"] if (engine and engine.ml_bundle) else 0,
                "updated_at": datetime.now().strftime("%H:%M:%S"),
            }


def generate_dashboard_verification_previews(show_window=False, auto_train=True, target_client_id=None):
    """Run an end-to-end verification preview on an enrolled database client (GREEN match
    showing current image + DB person image + Name, ID#, DOB) and an unregistered person
    (RED denied), saving `dashboard_match_green.jpg` and `dashboard_unknown_red.jpg`."""
    global door_unlocked_until, _cached_reference_portrait
    _cached_reference_portrait = None
    _cached_portrait_by_uid.clear()
    load_registered_users(auto_train=auto_train)

    frame_pos, unknown_crop_frame = _get_demo_frames(target_client_id=target_client_id)

    # 1. Positive Match Preview (Registered DB Client -> GREEN)
    dets_pos = analyze_frame(frame_pos)
    for d in dets_pos:
        if d["is_match"]:
            log_access(d["name"], "GRANTED", confidence=d["confidence"])
            unlock_door()
    dash_green = render_dashboard_frame(frame_pos, dets_pos)
    green_out = os.path.join(BASE_DIR, "dashboard_match_green.jpg")
    cv2.imwrite(green_out, dash_green)

    # 2. Negative / Unknown Face Preview (Not in Database -> RED)
    door_unlocked_until = 0.0
    dets_neg = analyze_frame(unknown_crop_frame)
    log_access("UNKNOWN", "DENIED", confidence=dets_neg[0]["confidence"] if dets_neg else 0.12)
    dash_red = render_dashboard_frame(unknown_crop_frame, dets_neg)
    red_out = os.path.join(BASE_DIR, "dashboard_unknown_red.jpg")
    cv2.imwrite(red_out, dash_red)

    print("\n" + "=" * 76)
    print("  DASHBOARD VERIFICATION PREVIEWS GENERATED")
    print("=" * 76)
    print(f"  [GREEN MATCH] Verified DB Client Dashboard : {green_out}")
    if dets_pos:
        mc = dets_pos[0].get("client") or {}
        print(
            f"                Name={dets_pos[0]['name']} | {mc.get('id_type', 'ID')}={mc.get('id_number', 'N/A')} | "
            f"DOB={mc.get('dob', 'N/A')} | Confidence={dets_pos[0]['confidence'] * 100:.1f}%"
        )
    print(f"  [RED DENIED]  Unknown Face Dashboard       : {red_out}")
    if dets_neg:
        print(f"                Identity={dets_neg[0]['name']} | Confidence={dets_neg[0]['confidence'] * 100:.1f}%")
    print("=" * 76)

    if show_window and ensure_raspberry_pi_display():
        try:
            cv2.imshow("Dashboard Preview - GREEN MATCH (Verified Client)", dash_green)
            cv2.imshow("Dashboard Preview - RED DENIED (Unknown)", dash_red)
            print("Showing preview windows (press any key in window or wait 4s)...")
            cv2.waitKey(4000)
            _close_all_opencv_windows()
        except Exception:
            pass

    return green_out, red_out


# ==========================================
# INTERACTIVE CLIENT CRUD HELPERS & CAMERA ENROLLMENT
# ==========================================
# Detailed Notes:
# - Provides user-friendly terminal prompts for creating, viewing, editing, and
#   deleting client records (`Name`, `DOB`, `Government Issued ID#` or
#   `University ID#`, `Role`) and adding client photos via file/folder paths or
#   live camera capture.
# ==========================================

def capture_client_images_from_camera(num_samples=5, client_name="New Client"):
    """Capture `num_samples` face images directly from the attached webcam for client enrollment."""
    cam = open_logitech_c270_camera()
    if cam is None:
        print(f"  [Camera Notice] No physical USB webcam detected ({CAMERA_MODEL_NAME}).")
        print("  Please add images by providing file or folder paths instead.")
        return []

    engine = get_vision_engine()
    captured = []
    print(f"\n  [Camera Enrollment] Capturing {num_samples} face sample(s) for '{client_name}'...")
    print("  Look at the camera. Capturing automatically whenever your face is detected (press 'q' to finish early).")

    last_capture_t = 0.0
    start_t = time.time()
    while len(captured) < num_samples and (time.time() - start_t) < 45.0:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.03)
            continue

        faces = engine.detect_faces(frame)
        disp = frame.copy()
        now = time.time()
        if faces:
            x, y, w, h = [int(v) for v in faces[0][:4]]
            cv2.rectangle(disp, (max(0, x), max(0, y)), (x + w, y + h), (40, 220, 75), 2)
            if now - last_capture_t >= 0.65:
                captured.append(frame.copy())
                last_capture_t = now
                print(f"    [+] Captured face image {len(captured)}/{num_samples}")

        cv2.putText(
            disp,
            f"Enrolling {client_name}: {len(captured)}/{num_samples} captured",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 220, 75),
            2,
        )
        try:
            cv2.imshow("Client Face Capture", disp)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
        except Exception:
            pass

    cam.release()
    try:
        cv2.destroyWindow("Client Face Capture")
    except Exception:
        pass
    return captured


def _prompt_id_type(default_val="Government Issued ID"):
    """Prompt user to choose between Government Issued ID and University ID (or custom)."""
    print("  Select Identification Type:")
    print("    [1] Government Issued ID (Driver License / Passport / National ID)")
    print("    [2] University ID (Student / Staff ID)")
    raw = input(f"  Enter 1 or 2 [default={default_val}]: ").strip()
    if raw == "1":
        return "Government Issued ID"
    if raw == "2":
        return "University ID"
    if raw:
        return raw
    return default_val


def _parse_input_paths(raw_str):
    """Split comma- or semicolon-separated file/folder paths entered by the user."""
    if not raw_str:
        return []
    parts = []
    for chunk in raw_str.replace(";", ",").split(","):
        cleaned = chunk.strip().strip('"').strip("'")
        if cleaned:
            parts.append(os.path.expanduser(cleaned))
    return parts


def _prompt_client_images_interactive(client_name):
    """Ask how the user wants to provide face images for a client (files/folder, webcam, or skip)."""
    print(f"\n  Add Face Images for '{client_name}':")
    print("    [1] Provide image/video file path(s) or folder path (.jpg, .png, .heic, .mp4)")
    print("    [2] Capture face images live using Camera")
    print("    [3] Skip for now (can add images later)")
    img_choice = input("  Select image option [1, 2, or 3] (default=1): ").strip() or "1"

    if img_choice == "1":
        raw_paths = input(
            "  Enter image file path(s) (comma-separated) or a folder path: "
        ).strip()
        paths = _parse_input_paths(raw_paths)
        valid = [p for p in paths if os.path.exists(p)]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            print(f"  [Warning] Path(s) not found: {missing}")
        return valid
    elif img_choice == "2":
        raw_n = input("  How many camera snapshots to capture? (default=5): ").strip()
        n_snap = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 5
        return capture_client_images_from_camera(num_samples=n_snap, client_name=client_name)
    return []


def cli_list_clients():
    """Display a formatted table of all client records stored in `face_system.db`."""
    clients = get_all_clients()
    print("\n" + "=" * 96)
    print(f"  REGISTERED CLIENT RECORDS IN DATABASE ({len(clients)} Total)")
    print("=" * 96)
    if not clients:
        print("  No client records found. Select 'Add New Client Record' to enroll a person.")
        print("=" * 96)
        return clients

    header = f"  {'ID':<4} {'Name':<24} {'DOB':<18} {'ID Type':<21} {'ID Number':<14} {'Imgs':<5} {'ML Status'}"
    print(header)
    print("  " + "-" * 92)
    for c in clients:
        ml_state = "TRAINED [OK]" if c["has_biometrics"] else "NEEDS IMAGES"
        print(
            f"  {c['id']:<4} {c['name'][:23]:<24} {c['dob'][:17]:<18} "
            f"{c['id_type'][:20]:<21} {c['id_number'][:13]:<14} {c['image_count']:<5} {ml_state}"
        )
    print("=" * 96)
    return clients


def cli_add_client():
    """Interactive CLI workflow to create a new client, enroll images, and train ML."""
    print("\n" + "=" * 74)
    print("  ADD NEW CLIENT RECORD TO ENCRYPTED DATABASE")
    print("=" * 74)
    name = input("  Enter Client Full Name: ").strip()
    if not name:
        print("  [Cancelled] Client name is required.")
        return

    dob = input("  Enter Date of Birth (DOB, e.g. YYYY-MM-DD): ").strip() or "Not Specified"
    id_type = _prompt_id_type(default_val="Government Issued ID")
    id_number = input(f"  Enter {id_type} Number: ").strip() or "PENDING"
    role = input("  Enter Role [default=CLIENT]: ").strip() or "CLIENT"

    image_sources = _prompt_client_images_interactive(name)
    try:
        res = add_client_record(
            name=name,
            dob=dob,
            id_type=id_type,
            id_number=id_number,
            image_sources=image_sources if image_sources else None,
            role=role,
            auto_train=True,
        )
        c = res["client"]
        enr = res["enrollment"]
        print(
            f"\n  [Success] Created Client #{c['id']}: {c['name']} | {c['id_type']}: {c['id_number']} | DOB: {c['dob']}"
        )
        print(
            f"            Enrolled {enr['added']} face image(s) "
            f"(skipped {enr['skipped_no_face']} without detectable face)."
        )
    except Exception as exc:
        print(f"\n  [Error] Could not add client: {exc}")


def _select_client_interactive(action_label="select"):
    """List clients and prompt user to select one by numeric ID or exact name."""
    clients = cli_list_clients()
    if not clients:
        return None
    raw = input(f"  Enter Client ID (or Name) to {action_label} (or press Enter to cancel): ").strip()
    if not raw:
        return None
    if raw.isdigit():
        client = get_client_by_id(int(raw))
        if client:
            return client
    for c in clients:
        if c["name"].lower() == raw.lower():
            return c
    print(f"  [Not Found] No client matching '{raw}'.")
    return None


def cli_edit_client():
    """Interactive CLI workflow to edit an existing client's details and/or images."""
    client = _select_client_interactive("edit")
    if not client:
        return

    print(f"\n  Editing Client #{client['id']} ({client['name']}) — Press Enter to keep current value:")
    new_name = input(f"  Full Name [{client['name']}]: ").strip() or client["name"]
    new_dob = input(f"  Date of Birth (DOB) [{client['dob']}]: ").strip() or client["dob"]

    print(f"  Current ID Type: {client['id_type']}")
    change_type = input("  Change ID Type? ([1] Government Issued ID, [2] University ID, Enter=keep): ").strip()
    if change_type == "1":
        new_id_type = "Government Issued ID"
    elif change_type == "2":
        new_id_type = "University ID"
    elif change_type:
        new_id_type = change_type
    else:
        new_id_type = client["id_type"]

    new_id_num = input(f"  {new_id_type} Number [{client['id_number']}]: ").strip() or client["id_number"]
    new_role = input(f"  Role [{client['role']}]: ").strip() or client["role"]

    print("\n  Image Management Options:")
    print("    [1] Keep existing images unchanged (default)")
    print("    [2] Add more images to this client (files/folder or camera)")
    print("    [3] Replace existing images with new images")
    img_opt = input("  Choose [1, 2, or 3] (default=1): ").strip() or "1"

    new_sources = None
    replace_flag = False
    if img_opt in ("2", "3"):
        replace_flag = (img_opt == "3")
        new_sources = _prompt_client_images_interactive(new_name)

    try:
        res = edit_client_record(
            user_id=client["id"],
            name=new_name,
            dob=new_dob,
            id_type=new_id_type,
            id_number=new_id_num,
            role=new_role,
            new_image_sources=new_sources,
            replace_images=replace_flag,
            auto_train=True,
        )
        updated = res["client"]
        print(
            f"\n  [Success] Updated Client #{updated['id']}: {updated['name']} | "
            f"{updated['id_type']}: {updated['id_number']} | DOB: {updated['dob']}"
        )
    except Exception as exc:
        print(f"\n  [Error] Could not update client: {exc}")


def cli_delete_client():
    """Interactive CLI workflow to delete a client record and re-train the ML model."""
    client = _select_client_interactive("delete")
    if not client:
        return

    confirm = input(
        f"  Are you sure you want to DELETE '{client['name']}' "
        f"({client['id_type']}: {client['id_number']})? [y/N]: "
    ).strip().lower()
    if confirm not in ("y", "yes"):
        print("  [Cancelled] Client was not deleted.")
        return

    try:
        deleted = delete_client_record(client["id"], remove_files=True, auto_train=True)
        print(f"\n  [Deleted] Removed '{deleted['name']}' from database and retrained ML model.")
    except Exception as exc:
        print(f"\n  [Error] Could not delete client: {exc}")


def cli_add_images_to_existing_client():
    """Interactive CLI shortcut to enroll additional photos/camera captures for an existing client."""
    client = _select_client_interactive("add images to")
    if not client:
        return
    sources = _prompt_client_images_interactive(client["name"])
    if not sources:
        print("  No new images provided.")
        return
    try:
        summary = add_images_to_client(client["id"], sources, replace_existing=False, auto_train=True)
        print(
            f"\n  [Success] Enrolled {summary['added']} new face image(s) for '{client['name']}' "
            f"and updated ML model!"
        )
    except Exception as exc:
        print(f"\n  [Error] Could not add images: {exc}")


# ==========================================
# MAIN & INTERACTIVE APPLICATION MENU
# ==========================================

def run_face_recognition_live():
    """Run the full live Multi-Client Face Recognition system with real-time ML
    database verification, folder auto-watcher, OpenCV GREEN/RED HUD, and Web Dashboard.
    Supports immediate clean stopping via:
      - Typing 'q', '0', 'stop', or 'exit' + Enter in the terminal
      - Pressing Ctrl+C in the terminal
      - Clicking [STOP / EXIT] or the window [X] close button in the OpenCV window
      - Pressing 'q' or ESC in the OpenCV window
      - Clicking 'Stop Camera & Exit to Menu' on the Web Dashboard
    """
    global running, _override_mode, _latest_dashboard_bgr
    running = True
    _override_mode = "live"
    _face_web_last_poll[0] = 0.0
    with _dashboard_lock:
        _latest_dashboard_bgr = None
    stop_event.clear()
    while not frame_queue.empty():
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            break

    initialize_database()
    initialize_gpio()
    generate_dashboard_verification_previews(show_window=False, auto_train=True)

    if len(known_client_records) == 0:
        print(
            "[Notice] 0 clients currently in database. Camera will mark all faces RED (UNKNOWN) "
            "until you add a client via the menu or Web Dashboard."
        )

    web_server = start_web_dashboard_server(WEB_DASHBOARD_PORT)

    print("\n" + "=" * 78)
    print("  LIVE CAMERA & ML DASHBOARD RUNNING")
    print(f"  Web Dashboard URL : http://127.0.0.1:{WEB_DASHBOARD_PORT}")
    print("  HOW TO STOP       : Type 'q' + Enter here in terminal, press Ctrl+C,")
    print("                      click [STOP / EXIT] or [X] on window, or press 'q'/ESC.")
    print("=" * 78)

    t1 = threading.Thread(target=capture_thread, daemon=True)
    t2 = threading.Thread(target=recognition_thread, daemon=True)
    t3 = threading.Thread(target=folder_watcher_thread, daemon=True)

    t1.start()
    t2.start()
    t3.start()

    has_display = ensure_raspberry_pi_display()
    gui_available = has_display and (threading.current_thread() is threading.main_thread())
    if not gui_available and web_server is not None:
        browser_cmd = os.environ.get("BROWSER", "").strip()
        if browser_cmd and os.path.exists(browser_cmd):
            try:
                subprocess.Popen(
                    [browser_cmd, f"http://127.0.0.1:{WEB_DASHBOARD_PORT}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
    window_created = False
    window_mapped = False

    try:
        while running and not stop_event.is_set() and t2.is_alive():
            # Non-blocking terminal stdin check so typing 'q' + Enter in VS Code terminal stops immediately
            if sys.stdin is not None and sys.stdin.isatty() and os.name != "nt":
                try:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.02 if gui_available else 0.2)
                    if ready:
                        cmd = sys.stdin.readline().strip().lower()
                        if cmd in ("q", "0", "stop", "exit"):
                            request_stop(f"Received '{cmd}' command from terminal")
                            break
                        elif cmd == "t":
                            load_registered_users(auto_train=True)
                except Exception:
                    if not gui_available:
                        t2.join(timeout=0.2)
            elif not gui_available:
                t2.join(timeout=0.2)

            if gui_available and running and not stop_event.is_set():
                with _dashboard_lock:
                    dash_frame = _latest_dashboard_bgr
                if dash_frame is None:
                    stop_event.wait(0.02)
                    continue
                try:
                    if window_created:
                        cv2.waitKey(1)
                    if window_created and window_mapped:
                        if cv2.getWindowProperty(DASHBOARD_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                            request_stop("Window closed therefore operation closed.")
                            break
                    if not window_created:
                        cv2.namedWindow(DASHBOARD_WINDOW_TITLE, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(DASHBOARD_WINDOW_TITLE, DASHBOARD_WIDTH, DASHBOARD_HEIGHT)
                        cv2.setMouseCallback(DASHBOARD_WINDOW_TITLE, _on_dashboard_mouse_click)
                        window_created = True

                    cv2.imshow(DASHBOARD_WINDOW_TITLE, dash_frame)
                    key = cv2.waitKey(25) & 0xFF
                    if not window_mapped:
                        try:
                            if cv2.getWindowProperty(DASHBOARD_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) >= 1:
                                window_mapped = True
                        except Exception:
                            pass
                    elif cv2.getWindowProperty(DASHBOARD_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        request_stop("Window closed therefore operation closed.")
                        break

                    if key in (ord("q"), ord("Q"), 27):
                        request_stop("Window closed therefore operation closed.")
                        break
                    elif key in (ord("t"), ord("T")):
                        load_registered_users(auto_train=True)
                except cv2.error:
                    if window_mapped:
                        request_stop("Window closed therefore operation closed.")
                        break
                    gui_available = False
                except Exception:
                    gui_available = False
    except KeyboardInterrupt:
        request_stop("KeyboardInterrupt (Ctrl+C)")

    request_stop()
    t2.join(timeout=2.5)
    t1.join(timeout=1.5)
    t3.join(timeout=1.0)
    _close_all_opencv_windows()
    stop_web_dashboard_server(web_server)
    cleanup_gpio()

    print("Face Recognition live session stopped cleanly.")


def run_sequential_option_1():
    """Execute Option 1: Sequential OS CPU Scheduling & Memory Allocation Simulator (`sequential.py`)."""
    seq_mod = importlib.import_module("sequential")
    if hasattr(seq_mod, "run_sequential_simulation"):
        seq_mod.run_sequential_simulation()
    else:
        seq_mod.main()


def run_special_project_menu():
    """Interactive Multi-Client Biometric CRUD & Application Menu."""
    initialize_database()
    while True:
        print("\n" + "=" * 78)
        print("  MULTI-CLIENT BIOMETRIC FACE RECOGNITION & OS ASSESSMENT MENU")
        print("=" * 78)
        print("  CLIENT DATABASE RECORDS (SQLite AES-256 + OpenSSH Ed25519 + ML)")
        print("    [1] Add New Client Record      (Name, DOB, Gov/University ID#, + Images)")
        print("    [2] Edit Client Record         (Update Name, DOB, ID#, Role, or Images)")
        print("    [3] Delete Client Record       (Remove Client & Biometrics from Database)")
        print("    [4] View All Client Records    (List Registered Clients, DOB & IDs)")
        print("    [5] Add Images to Client       (From Image Files/Folder or Live Camera)")
        print("-" * 78)
        print("  MACHINE LEARNING & LIVE APPLICATION")
        print("    [6] Run Face Recognition App   (Live Camera + ML Green/Red Dashboard)")
        print("    [7] Train / Rebuild ML Model   (Train Multi-Client ML & Security Audit)")
        print("    [8] Dashboard Demo Previews    (Generate Match [GREEN] & Unknown [RED])")
        print("    [9] Security Audit Report      (Verify SSH Keys, AES-256 DB & HMAC Logs)")
        print("    [10] Mid-Module Assessment     (OS Stats + 6-Panel Chart PNG + Htop)")
        print("    [11] Live OS Graphical & Htop  (Live Web :8766 + GUI + Live Memory Graph)")
        print("    [0] Exit")
        print("=" * 78)

        try:
            choice = input("Select an option [1-11, or 0 to exit]: ").strip()
        except (EOFError, KeyboardInterrupt):
            request_stop()
            _close_all_opencv_windows()
            print("\nExiting.")
            break

        if choice == "1":
            cli_add_client()
        elif choice == "2":
            cli_edit_client()
        elif choice == "3":
            cli_delete_client()
        elif choice == "4":
            cli_list_clients()
        elif choice == "5":
            cli_add_images_to_existing_client()
        elif choice == "6":
            run_face_recognition_live()
        elif choice == "7":
            train_ml_model()
            print_security_audit_report()
        elif choice == "8":
            generate_dashboard_verification_previews(show_window=True)
        elif choice == "9":
            print_security_audit_report()
        elif choice == "10":
            run_sequential_option_1()
        elif choice == "11":
            seq_mod = importlib.import_module("sequential")
            seq_mod.run_sequential_simulation(launch_live_dashboard=True)
        elif choice in ("0", "q", "exit"):
            request_stop()
            _close_all_opencv_windows()
            print("Exiting.")
            break
        else:
            print("Invalid selection. Please enter a number from 0 to 11.")


def main():
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ("--add",):
            cli_add_client()
            return
        elif arg in ("--edit",):
            cli_edit_client()
            return
        elif arg in ("--delete",):
            cli_delete_client()
            return
        elif arg in ("--list", "--clients"):
            cli_list_clients()
            return
        elif arg in ("1", "--option1", "--sequential"):
            run_sequential_option_1()
            return
        elif arg in ("2", "6", "--special", "--live", "--run"):
            run_face_recognition_live()
            return
        elif arg in ("3", "7", "--train"):
            train_ml_model()
            print_security_audit_report()
            return
        elif arg in ("4", "8", "--demo"):
            generate_dashboard_verification_previews(show_window=False)
            return
        elif arg in ("5", "9", "--audit"):
            print_security_audit_report()
            return

    if not sys.stdin.isatty():
        train_ml_model()
        print_security_audit_report()
        generate_dashboard_verification_previews(show_window=False)
        return

    run_special_project_menu()


if __name__ == "__main__":
    main()
