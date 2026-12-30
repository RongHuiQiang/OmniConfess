#!/usr/bin/env python3
import os

os.environ.setdefault('MMHALU_MODEL_ROOT',
                      os.environ.get('MMHALU_MODEL_ROOT_OMNI', '/dev/shm'))

from omniconfess.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
