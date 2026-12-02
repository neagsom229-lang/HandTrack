"""Shared test environment: set server secrets before any test imports the app."""

import os

os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("AUTH_PASSWORD", "test-password-12345")
os.environ.setdefault("TOKEN_SECRET", "0123456789abcdef-test-token-secret")
