r"""Where Air Writer keeps its files.

Run as Python scripts, that is this folder. Run as AirWriter.exe, it is the folder the exe is in,
so the exe and the scripts share models\, text_strokes\ and texts\ (fine-tuning with
finetune_letters.py updates the network the exe uses).
"""
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
