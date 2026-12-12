"""Offline checks using temporary images, no field data or pretrained weights."""

import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image

import dcm


class TestDCM(unittest.TestCase):
    def test_paper_group_counts_and_repeatability(self):
        groups = [f"0.23/group_{i}" for i in range(250)]
        split = dcm.group_split(groups)
        self.assertEqual(Counter(split.values()), {"train": 200, "val": 25, "test": 25})
        self.assertEqual(split, dcm.group_split(groups[::-1] + groups))

    def test_reject_duplicate_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.csv"
            path.write_text("group,split\na,train\nb,val\nc,test\na,test\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                dcm.group_split(["a", "b", "c"], path)

    def test_train_evaluate_predict(self):
        torch.set_num_threads(min(2, torch.get_num_threads()))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "data"
            for i in range(3):
                group = root / "wind_0.23" / f"group_{i}"
                group.mkdir(parents=True)
                for j in range(2):
                    Image.new("RGB", (256, 256), (70, i * 20, j * 25)).save(
                        group / f"Image_000{j}_{34.9 + j:.1f}.png"
                    )
            run = Path(folder) / "run"
            args = Namespace(data=root, split=None, out=run, device=torch.device("cpu"),
                             batch_size=2, workers=0, no_pretrained=True, film_layers=3, epochs=1)
            with redirect_stdout(io.StringIO()):
                dcm.train(args)
            args.checkpoint = run / "best_model.pth"
            args.out = None
            with redirect_stdout(io.StringIO()):
                dcm.evaluate(args)
            with (run / "test/evaluation_results_uncertainty.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(row["true"]) for row in rows], [34.9, 35.9])
            self.assertEqual(len({Path(row["image"]).parent for row in rows}), 1)
            self.assertEqual(rows[0]["wind_m_s"], "0.23")
            args.image = root / rows[0]["image"]
            args.wind = 0.23
            with redirect_stdout(io.StringIO()) as output:
                dcm.predict(args)
            result = json.loads(output.getvalue())
            self.assertGreater(result["std_mg_m3"], 0)
            self.assertAlmostEqual(result["mean_mg_m3"], float(rows[0]["pred_mean"]), places=4)
            self.assertAlmostEqual(result["std_mg_m3"], float(rows[0]["pred_std"]), places=4)


if __name__ == "__main__":
    unittest.main()
