"""Offline checks for geometry and reporting."""
from modules.geometry import compute_lateral_error, compute_heading_error
from summarize import describe
from contextlib import redirect_stdout
from io import StringIO

for width in (100, 200, 400):
    for shift in range(-50, 51):
        left = [0, 0, 0, 400 - width / 2 + shift]
        right = [0, 0, 0, 400 + width / 2 + shift]
        pixels, metres, centre = compute_lateral_error(left, right, 600, 800)
        assert pixels == shift and abs(metres - 3.5 * shift / width) < 1e-9
        assert compute_heading_error(left, right, 600) == 0
assert compute_lateral_error(None, None, 600, 800) == (None, None, None)
row = dict(has_detection="True", has_gt="True", accuracy="1",
           rmse="5", cte_error=".2", latency="10")
missing = dict(row, has_detection="False", accuracy="0", latency="20")
out = StringIO()
with redirect_stdout(out):
    describe("mixed", [row, missing])
    describe("empty", [missing])
assert "2 | 1 | 1 | 1.0000 | 5.0000 | 0.2000 | 15.00 | 20.00" in out.getvalue()
assert "1 | 0 | 0 | n/a" in out.getvalue()
print("303 offsets, missing lanes and both reporting cases passed")
