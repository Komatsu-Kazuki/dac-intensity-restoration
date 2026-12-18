"""Start the GUI:  python restore_gui.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dac_restore.gui import main

if __name__ == '__main__':
    main()
