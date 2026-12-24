import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from ssl_lab.__main__ import main
    sys.exit(main(sys.argv[1:]))
