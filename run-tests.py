#!/usr/bin/env python
"""
run all the unit tests (API, model, logger) with: python run-tests.py
"""

import sys
import unittest

suite = unittest.defaultTestLoader.discover("unittests", pattern="*Tests.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
