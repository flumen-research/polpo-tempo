import tempfile
import unittest
from pathlib import Path

from examples.forecast_csv import read_prices


class Panel(unittest.TestCase):
    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "prices.csv"
            for header, row, n in [
                ("A,A", "1,2", 32), ("A", "1", 32), ("A,B", "1,2", 31),
                ("A,B", "1", 32), ("A,B", "1,", 32), ("A,B", "nan,1", 32),
                ("A,B", "0,1", 32), ("A,B", "1,inf", 32),
            ]:
                path.write_text(header + "\n" + (row + "\n") * n)
                self.assertRaises(ValueError, read_prices, path)
