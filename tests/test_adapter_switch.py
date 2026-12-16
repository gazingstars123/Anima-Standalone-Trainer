import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class AdapterSwitchTest(unittest.TestCase):
    def test_exact_restore_on_both_devices(self):
        tree = ast.parse((Path(__file__).parents[1] / "anima_gen.py").read_text(encoding="utf-8-sig"))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("_remember_dora", "_restore_dora", "manage_lora")]
        state = {"path": "old", "mul": 1.0}
        env = dict(torch=torch, CURRENT_LORA=state, logger=SimpleNamespace(info=lambda msg: None))
        exec(compile(tree, "anima_gen.py", "exec"), env)
        layer = torch.nn.Linear(8, 8, bias=False)
        original = layer.weight.detach().clone()
        net = SimpleNamespace(text_encoder_loras=[], unet_loras=[SimpleNamespace(org_module=layer)])
        env["_remember_dora"](net, {"proj.dora_scale": torch.ones(8)})
        with torch.no_grad():
            layer.weight.mul_(3)
        models = {"dit": layer, "dit_secondary": copy.deepcopy(layer)}
        env["manage_lora"](None, models, None, 1.0)
        for model in models.values():
            self.assertTrue(torch.equal(model.weight, original))
            self.assertFalse(hasattr(model, "_dora_original"))
        self.assertIsNone(state["path"])
