"""Cross-cutting monorepo contract and hygiene checks for SALLAVI Milestone 01."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_required_top_level_files_exist() -> None:
    expected = [
        ".env.example",
        ".gitignore",
        "Cargo.toml",
        "Cargo.lock",
        "README.md",
        "docker-compose.yml",
        "pyproject.toml",
        "rust-toolchain.toml",
    ]
    for rel in expected:
        assert (REPO_ROOT / rel).is_file(), f"Missing required root file: {rel}"


def test_env_example_contains_essential_configuration() -> None:
    content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    required_keys = [
        "API_HOST=",
        "API_PORT=",
        "CORS_ALLOWED_ORIGINS=",
        "POSTGRES_USER=",
        "POSTGRES_PASSWORD=",
        "POSTGRES_DB=",
        "DATABASE_URL=",
        "QDRANT_URL=",
        "QDRANT_COLLECTION_NAME=",
        "QDRANT_DENSE_VECTOR_SIZE=1024",
        "AI_WORKER_HOST=",
        "AI_WORKER_PORT=",
        "SALLAVI_EXTRACTION_PROVIDER=",
        "SALLAVI_EXTRACTION_BASE_URL=",
        "SALLAVI_EXTRACTION_API_KEY=",
        "SALLAVI_EXTRACTION_MODEL=",
        "SALLAVI_EXTRACTION_TIMEOUT_SECS=",
        "INGESTION_MAX_DOCUMENT_BYTES=",
        "AI_EMBEDDING_MODEL=BAAI/bge-m3",
    ]
    for key in required_keys:
        assert key in content, f"Missing config key in .env.example: {key}"


def test_forbidden_legacy_name_is_absent() -> None:
    forbidden = "".join(["j", "a", "r", "v", "i", "s"])
    ignored_dirs = {".git", ".venv", "target", "__pycache__", ".pytest_cache"}
    for path in REPO_ROOT.rglob("*"):
        if any(part in ignored_dirs for part in path.parts) or not path.is_file():
            continue
        if path.suffix in {".png", ".jpg", ".lock"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert forbidden not in text.lower(), f"Forbidden legacy name found in {path}"
