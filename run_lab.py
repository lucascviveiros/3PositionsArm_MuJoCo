"""Run the MuJoCo Physics Lab from the project root."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mujoco_lab.app import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

