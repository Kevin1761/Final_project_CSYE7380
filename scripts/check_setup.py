"""
Check that this machine is ready to run Verity, and say how to fix what isn't.

Run from the repo root, with the virtual environment active:
    python scripts/check_setup.py
"""
import importlib
import importlib.util
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results = []


def report(ok, name, detail="", fix=""):
    tag = "[OK]  " if ok is True else ("[--]  " if ok is None else "[FAIL]")
    results.append(ok)
    print(f"{tag} {name}" + (f": {detail}" if detail else ""))
    if ok is False and fix:
        print(f"         fix: {fix}")


def check(name, fn, fix=""):
    try:
        out = fn()
        if isinstance(out, tuple):
            report(*out[:1], name, *out[1:2], fix)
        else:
            report(True, name, out or "", fix)
    except Exception as exc:
        report(False, name, f"{type(exc).__name__}: {exc}", fix)


print("Verity setup check\n")

# 1. Python
v = sys.version_info
report(v >= (3, 10), "Python version", f"{v.major}.{v.minor}.{v.micro}",
       "Install Python 3.10 or newer and recreate .venv")
in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
report(True if in_venv else False, "Virtual environment active", sys.prefix,
       r"Run .venv\Scripts\Activate.ps1 first")

# 2. Packages
PACKAGES = [
    ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("sqlalchemy", "sqlalchemy"), ("pymysql", "pymysql"),
    ("openai", "openai"), ("pydantic", "pydantic"), ("torch", "torch"), ("transformers", "transformers"),
    ("sentence-transformers", "sentence_transformers"), ("rapidfuzz", "rapidfuzz"), ("requests", "requests"),
    ("beautifulsoup4", "bs4"), ("pypdf", "pypdf"), ("python-docx", "docx"), ("numpy", "numpy"),
]
missing = []
for pip_name, module in PACKAGES:
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(pip_name)
try:
    importlib.import_module("python_multipart")
except Exception:
    try:
        importlib.import_module("multipart")
    except Exception:
        missing.append("python-multipart")
report(not missing, "Required packages", "all installed" if not missing else "missing " + ", ".join(missing),
       "pip install -r requirements.txt")

optional = [m for m, mod in (("datasets", "datasets"), ("scikit-learn", "sklearn"), ("trafilatura", "trafilatura"),
                             ("langgraph", "langgraph"))
            if importlib.util.find_spec(mod) is None]
report(None if optional else True, "Optional packages (training, better page extraction, agent)",
       "all installed" if not optional else "not installed: " + ", ".join(optional))

# 3. OpenAI key
key = os.getenv("OPENAI_API_KEY", "")
report(bool(key), "OPENAI_API_KEY", f"set ({key[:5]}...{key[-4:]})" if key else "not set",
       'setx OPENAI_API_KEY "sk-..." then close and reopen VS Code / the terminal')

# 4. GPU
def gpu():
    import torch
    if torch.cuda.is_available():
        return True, f"CUDA, {torch.cuda.get_device_name(0)}"
    return None, f"CPU only (torch {torch.__version__}); works, just slower. See README for GPU setup."
check("PyTorch device", gpu)

# 5. Database
def database():
    from sqlalchemy import create_engine, inspect
    from practice.database import DATABASE_URL
    insp = inspect(create_engine(DATABASE_URL))
    tables = set(insp.get_table_names())
    needed = {"verification_task", "claim", "evidence", "document", "document_chunk"}
    if needed - tables:
        return False, f"missing tables: {', '.join(sorted(needed - tables))}"
    columns = {
        "claim": {"features", "mlp_verdict", "explanation", "agent_trace"},
        "evidence": {"nli_entailment", "chunk_id"},
        "verification_task": {"document_id"},
    }
    for table, cols in columns.items():
        have = {c["name"] for c in insp.get_columns(table)}
        if cols - have:
            return False, f"{table} is missing columns {', '.join(sorted(cols - have))}"
    return True, "connected, all tables and columns present"
check("MySQL database", database,
      "Start MySQL (Get-Service *mysql*), check the URL in practice/database.py, then python scripts/setup_db.py")

# 6. MLP model
def mlp():
    from backend.service import mlp_aggregator
    if not mlp_aggregator.MODEL_PATH.exists():
        return False, f"no model at {mlp_aggregator.MODEL_PATH}"
    if mlp_aggregator.get() is None:
        return False, "model file exists but its features don't match the code"
    return True, "loaded"
check("MLP verdict model", mlp,
      "python ml/build_training_data.py --n 6000, then python ml/train_mlp.py (the backend falls back to rules meanwhile)")

# 7. Frontend
page = ROOT / "frontend" / "verity.html"
main_py = (ROOT / "backend" / "main.py").read_text(encoding="utf-8", errors="ignore") if (ROOT / "backend" / "main.py").exists() else ""
report(page.exists(), "Web page file", str(page.relative_to(ROOT)), "Put verity.html in the frontend folder")
report("StaticFiles" in main_py, "Web page served by FastAPI", "/app/verity.html" if "StaticFiles" in main_py else "mount missing in backend/main.py",
       'Add: app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")')

# 8. Sample data
sample = ROOT / "samples" / "Lumora_Robotics_2025_Annual_Report.pdf"
report(True if sample.exists() else None, "Sample annual report", str(sample.relative_to(ROOT)) if sample.exists() else "not found (needed by scripts/smoke_test.py)")

failed = results.count(False)
print("\n" + ("Ready. Start the backend with: uvicorn backend.main:app --reload" if not failed
              else f"{failed} problem(s) to fix first. See README.md, section 'Common problems'."))
sys.exit(1 if failed else 0)