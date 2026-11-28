import sys

if len(sys.argv) > 1:
    from estudio.cli import main
else:
    from estudio.gui.app import main
main()
