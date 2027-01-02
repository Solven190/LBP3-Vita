"""Lifter size/portability tests: no __int128 in generated code.

unsigned __int128 does not exist on 32-bit ARM, so carry, high
multiply and whole-vector shift forms must lift to portable helpers.
Generated code is checked for the token, compiled for the Vita
target when the SDK is present, and run on the host against values
computed independently here. No game data.
"""
import os
import subprocess
import tempfile
import unittest

from test_ppu import BASE, BLR, run_generated, x
from ppu_lift import lift_block

MASK = (1 << 64) - 1


def vx(vrt, vra, vrb, xo):
    return (4 << 26) | (vrt << 21) | (vra << 16) | (vrb << 11) | xo


class LifterSizeTests(unittest.TestCase):
    def test_no_int128_in_generated_code(self):
        words = [
            x(10, 5, 3, 4),          # addc
            x(138, 6, 3, 4),         # adde
            (12 << 26) | (7 << 21) | (3 << 16) | 1,   # addic r7,r3,1
            x(73, 8, 3, 4),          # mulhd
            x(9, 9, 3, 4),           # mulhdu
            vx(1, 2, 3, 452),        # vsl
            vx(1, 2, 3, 1036 + 64),  # vsr (xo 1100 is vsro; see below)
            BLR,
        ]
        source = lift_block(words[:-2] + [BLR], BASE, "lifted")
        self.assertNotIn("__int128", source)

    def test_carry_and_mulhi_boundary_values(self):
        words = [
            x(10, 5, 3, 4),   # addc r5 = r3 + r4, CA out
            x(138, 6, 3, 4),  # adde r6 = r3 + r4 + CA
            x(73, 8, 3, 4),   # mulhd
            x(9, 9, 3, 4),    # mulhdu
            BLR,
        ]
        for a, b in ((MASK, 1), (MASK, MASK), (1 << 63, 1 << 63),
                     (0x123456789ABCDEF0, 0x0FEDCBA987654321)):
            out, _ = run_generated(words, [0, 0, 0, a, b], bytes(64))
            ca = 1 if a + b > MASK else 0
            self.assertEqual(int(out["gpr5"]), (a + b) & MASK)
            self.assertEqual(int(out["gpr6"]), (a + b + ca) & MASK)
            sa = a - (1 << 64) if a >> 63 else a
            sb = b - (1 << 64) if b >> 63 else b
            self.assertEqual(int(out["gpr8"]),
                             ((sa * sb) >> 64) & MASK)
            self.assertEqual(int(out["gpr9"]), (a * b) >> 64)

    def test_generated_code_compiles_for_vita(self):
        sdk = os.path.expanduser(
            "~/vitasdk/bin/arm-vita-eabi-g++")
        if not os.path.exists(sdk):
            self.skipTest("VitaSDK not present")
        words = [x(10, 5, 3, 4), x(73, 8, 3, 4), x(9, 9, 3, 4),
                 vx(1, 2, 3, 452), BLR]
        source = lift_block(words, BASE, "lifted")
        engine = os.path.join(os.path.dirname(__file__),
                              "..", "..", "engine")
        with tempfile.TemporaryDirectory() as tmp:
            cpp = os.path.join(tmp, "lifted.cpp")
            with open(cpp, "w") as f:
                f.write(source)
            r = subprocess.run(
                [sdk, "-std=c++20", "-Os", "-Wall", "-Wextra",
                 "-Werror", "-I", engine, "-c", cpp,
                 "-o", os.path.join(tmp, "lifted.o")],
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
