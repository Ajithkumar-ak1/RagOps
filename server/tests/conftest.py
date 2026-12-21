import os

from cryptography.fernet import Fernet

os.environ.setdefault("ENV", "test")
os.environ.setdefault("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")
os.environ.setdefault("FERNET_KEY", Fernet.generate_key().decode("utf-8"))
os.environ.setdefault("OFFLINE_MODE", "true")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
