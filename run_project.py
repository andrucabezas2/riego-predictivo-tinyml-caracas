"""
run_project.py
==============
Orquestador unico para reproducir, verificar e iniciar el Sistema Predictivo
de Riego Automatizado con TinyML en cualquier computadora (Windows / Linux / macOS)
sin requerir conexion a internet.

Ejemplos de uso:
  python run_project.py --serve        # Inicia el servidor local PWA en http://localhost:8000
  python run_project.py --test         # Ejecuta toda la suite de pruebas automatizadas (pytest)
  python run_project.py --rebuild-ml   # Regenera dataset, entrena, cuantiza INT8 y crea graficos 300 DPI
  python run_project.py --all          # Ejecuta pipeline TinyML + pruebas + inicia el servidor
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

ML_SCRIPTS = [
    "ml_pipeline/01_data_generator.py",
    "ml_pipeline/02_eda_preprocess.py",
    "ml_pipeline/03_train_model.py",
    "ml_pipeline/04_quantize_tflm.py",
    "ml_pipeline/05_evaluate_metrics.py",
]


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 68}\n>> {title}\n{'=' * 68}")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        print(f"\n[ERROR] Fallo en paso: {title} (codigo {res.returncode})")
        sys.exit(res.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orquestador reproducible del Sistema Predictivo de Riego TinyML."
    )
    parser.add_argument("--rebuild-ml", action="store_true", help="Reconstruye dataset, modelo INT8 y metricas.")
    parser.add_argument("--test", action="store_true", help="Ejecuta pruebas unitarias y de seguridad (pytest).")
    parser.add_argument("--serve", action="store_true", help="Inicia la aplicacion web local en puerto 8000.")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP local (por defecto: 8000).")
    parser.add_argument("--production", action="store_true", help="Oculta atajos de PIN de modo demo en la UI.")
    parser.add_argument("--all", action="store_true", help="Ejecuta --rebuild-ml, --test y --serve en secuencia.")
    args = parser.parse_args()

    if not (args.rebuild_ml or args.test or args.serve or args.all):
        args.serve = True

    if args.rebuild_ml or args.all:
        for script in ML_SCRIPTS:
            run_step([sys.executable, script], f"Pipeline TinyML: {script}")

    if args.test or args.all:
        run_step([sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-v"], "Suite de Pruebas Pytest")

    if args.serve or args.all:
        import os
        if args.production:
            os.environ["TINYML_DEMO_MODE"] = "0"
        print(f"\n{'=' * 68}")
        print(f"  Servidor Local PWA iniciado en: http://localhost:{args.port}")
        print("  Modo 100% Offline / LAN activo (Ctrl + C para detener)")
        print(f"{'=' * 68}\n")
        import uvicorn
        uvicorn.run("user_app.backend.app:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
