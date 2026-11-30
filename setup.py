"""Create the project virtual environment and install its dependencies."""

import os
from pathlib import Path
import subprocess
import sys
import venv


def create_venv():
    project_dir = Path(__file__).resolve().parent
    requirements = project_dir / "requirements.txt"
    if not requirements.is_file():
        raise SystemExit(f"Requirements file not found: {requirements}")

    venv_dir = project_dir / ".venv"
    python = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    if not python.is_file():
        if sys.version_info[:2] != (3, 12):
            raise SystemExit("Use Python 3.12 to create the project virtual environment.")
        venv.create(venv_dir, with_pip=True)

    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(requirements)],
        cwd=project_dir,
        check=True,
    )


if __name__ == "__main__":
    create_venv()
