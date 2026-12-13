"""CPU-only regression tests. Extract the actual calculations without importing torch."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


def select_nodes(path, predicate):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
    nodes = sorted(filter(predicate, ast.walk(tree)), key=lambda n: n.lineno)
    return compile(ast.Module(body=nodes, type_ignores=[]), path, "exec")


class TrainingTests(unittest.TestCase):
    def test_resume_offsets(self):
        names = {"num_update_steps_per_epoch", "(epoch_to_start, updates_in_epoch)",
                 "batches_to_skip", "global_step"}
        code = select_nodes("train_network.py", lambda n: isinstance(n, ast.Assign)
                            and ast.unparse(n.targets[0]) in names
                            and not isinstance(n.value, ast.Constant))
        for batches, accum, step, epoch, offset in [
            (100, 4, 50, 2, 0), (100, 4, 51, 2, 4),
            (101, 4, 25, 0, 100), (101, 4, 26, 1, 0), (101, 4, 27, 1, 4),
            (10, 1, 17, 1, 7), (3, 8, 2, 2, 0)
        ]:
            with self.subTest(batches=batches, accum=accum, step=step):
                env = dict(math=math, args=SimpleNamespace(gradient_accumulation_steps=accum),
                           train_dataloader=range(batches), initial_step=step)
                exec(code, env)
                self.assertEqual((env["global_step"], env["epoch_to_start"], env["batches_to_skip"]),
                                 (step, epoch, offset))

    def test_lokr_shapes(self):
        code = select_nodes("networks/lora_anima.py", lambda n: isinstance(n, ast.FunctionDef)
                            and n.name == "_saved_lokr_layout")
        env = {}
        exec(code, env)
        layout = env["_saved_lokr_layout"]
        sd = {"layer.lokr_w1": SimpleNamespace(shape=(8, 8)),
              "layer.lokr_w2": SimpleNamespace(shape=(512, 128))}
        self.assertEqual(layout(sd, "layer"), ((8, 8), (512, 128), True))
        del sd["layer.lokr_w2"]
        sd["layer.lokr_w2_a"] = SimpleNamespace(shape=(512, 16))
        sd["layer.lokr_w2_b"] = SimpleNamespace(shape=(16, 128))
        self.assertEqual(layout(sd, "layer"), ((8, 8), (512, 128), False))
        sd["layer.lokr_w2_b"].shape = (8, 128)
        with self.assertRaises(ValueError):
            layout(sd, "layer")


if __name__ == "__main__":
    unittest.main()
