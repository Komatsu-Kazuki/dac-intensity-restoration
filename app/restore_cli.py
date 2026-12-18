"""Command line:  python restore_cli.py DATA.hkl INFO.cif -o OUT.hkl   (-h for options)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dac_restore.cli import main

if __name__ == '__main__':
    main()
