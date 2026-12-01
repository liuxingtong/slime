"""Inspect ReTool's tool observation and slime's SFT sample without GPU.

The parser, observation builder, SFT rollout and mask generator are real source
functions. The tool executor and tokenizer are deliberately tiny local fakes.
"""

import argparse
import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None):
        rendered = "".join(f"[{message['role']}]{message['content']}\n" for message in messages)
        if add_generation_prompt:
            rendered += "[assistant]"
        return [ord(char) for char in rendered] if tokenize else rendered


class Sample:
    def __init__(self, messages):
        self.prompt = messages
        self.metadata = {}
        self.tokens = []
        self.response_length = 0
        self.loss_mask = []
        self.reward = None


class Buffer:
    def __init__(self, sample):
        self.sample = sample

    def get_samples(self, count):
        assert count == 1
        return [[self.sample]]


async def retool_demo():
    class Registry:
        async def execute_tool(self, name, arguments):
            assert name == "code_interpreter" and arguments == {"code": "print(1+1)"}
            return "2"

    stub("jinja2", Template=object)
    stub("slime")
    stub("slime.rollout")
    stub("slime.rollout.sglang_rollout", GenerateState=object)
    stub("slime.rollout.rm_hub")
    stub("slime.rollout.rm_hub.math_dapo_utils", compute_score=lambda *args, **kwargs: None)
    stub("slime.utils")
    stub("slime.utils.http_utils", post=lambda *args: None)
    stub("slime.utils.types", Sample=Sample)
    stub(
        "tool_sandbox",
        SEMAPHORE=asyncio.Semaphore(1),
        TOOL_CONFIGS={},
        tool_registry=Registry(),
    )
    sys.path.insert(0, str(ROOT / "examples/retool"))
    module = load("generate_with_retool", ROOT / "examples/retool/generate_with_retool.py")
    action_text = '<tool_call>{"name":"code_interpreter","arguments":{"code":"print(1+1)"}}</tool_call>'
    action, content = module.postprocess_predictions(action_text)
    observation, done = await module.execute_predictions(action_text)
    print("ReTool: actual parser and observation builder; fake tool execution")
    print(f"  model action: {action_text}")
    print(f"  parsed: action={action}, code={content!r}, done={done}")
    print(f"  tool observation: {observation.strip()!r}")


def sft_demo():
    stub("transformers", AutoTokenizer=object)
    mask_module = load("slime.utils.mask_utils", ROOT / "slime/utils/mask_utils.py")
    tokenizer = CharTokenizer()
    stub(
        "slime.utils.processing_utils",
        load_tokenizer=lambda *args, **kwargs: tokenizer,
        load_processor=lambda *args, **kwargs: None,
    )
    module = load("slime.rollout.sft_rollout", ROOT / "slime/rollout/sft_rollout.py")
    messages = [
        {"role": "user", "content": "What is 1+1?"},
        {"role": "assistant", "content": "2"},
    ]
    sample = Sample(messages)
    args = SimpleNamespace(hf_checkpoint="fake", loss_mask_type="distill_qwen", rollout_batch_size=1)
    # Use the actual mask generator. Only tokenizer IDs/chat template are simulated.
    module.MASK_GENERATOR = mask_module.MultiTurnLossMaskGenerator(tokenizer, tokenizer_type="distill_qwen")
    module.generate_rollout(args, 0, Buffer(sample))
    print("SFT: actual sft_rollout and mask generator; fake character tokenizer")
    print(f"  messages: {messages}")
    print(f"  response_length={sample.response_length}, response_mask={sample.loss_mask}, reward={sample.reward}")
    print(f"  all_token_count={len(sample.tokens)} (character IDs, not Qwen tokens)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("retool", "sft", "both"), default="both")
    selected = parser.parse_args().mode
    if selected in ("retool", "both"):
        asyncio.run(retool_demo())
    if selected in ("sft", "both"):
        if selected == "sft":
            stub("slime")
            stub("slime.rollout")
            stub("slime.utils")
        sft_demo()
