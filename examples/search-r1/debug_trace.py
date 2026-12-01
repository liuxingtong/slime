"""Step through the real Search-R1 generate/reward functions without CUDA.

Only SGLang, the search service, and slime's heavyweight imports are replaced.
This does not train a model or verify the distributed runtime.
"""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(character) for character in text]}


class FakeGenerateState:
    def __init__(self, args):
        self.tokenizer = FakeTokenizer()


class FakeSample:
    class Status:
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"

    def __init__(self, prompt, label):
        self.prompt = prompt
        self.label = label
        self.response = ""
        self.tokens = []
        self.response_length = 0
        self.loss_mask = []
        self.reward = None
        self.status = None

    def append_response_tokens(self, args, tokens, **kwargs):
        pass  # generate() sets the complete token and mask arrays before return.


RESPONSES = [
    "<think>Find the capital.</think><search>France capital</search>",
    "<think>The evidence says Paris.</think><answer>Paris</answer>",
]


async def fake_post(url, payload):
    response = RESPONSES.pop(0)
    print(f"SGLang /generate (mock): {response}")
    return {
        "text": response,
        "meta_info": {
            "finish_reason": {"type": "stop"},
            "output_token_logprobs": [[-0.1, ord(character)] for character in response],
        },
    }


def install_import_stubs():
    names = {
        "slime": {},
        "slime.rollout": {},
        "slime.rollout.sglang_rollout": {"GenerateState": FakeGenerateState},
        "slime.utils": {},
        "slime.utils.http_utils": {"post": fake_post},
        "slime.utils.types": {"Sample": FakeSample},
    }
    for name, attributes in names.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module


def load_real_example():
    spec = importlib.util.spec_from_file_location("generate_with_search", HERE / "generate_with_search.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


async def main():
    install_import_stubs()
    example = load_real_example()

    async def fake_search(query):
        print(f"search tool (mock): query={query!r}")
        return "Doc 1(Title: France) Paris is the capital of France."

    example.search = fake_search
    prompt = "<answer>demonstration</answer>\n<|im_start|>assistant\n"
    sample = FakeSample(prompt, {"ground_truth": {"target": ["Paris"]}})
    args = SimpleNamespace(partial_rollout=False, sglang_router_ip="127.0.0.1", sglang_router_port=30000)

    sample = await example.generate(args, sample, {"temperature": 1.0})
    sample.reward = await example.reward_func(args, sample)

    response_ids = sample.tokens[-sample.response_length :]
    assert len(response_ids) == len(sample.loss_mask) == len(sample.rollout_log_probs)
    assert sample.status == FakeSample.Status.COMPLETED
    assert sample.reward == 1.0

    print("\nresponse spans (real generate() mask):")
    for mask in (1, 0):
        text = "".join(chr(token) for token, flag in zip(response_ids, sample.loss_mask) if flag == mask)
        print(f"  mask={mask}: {text!r}")
    print(f"reward (real reward_func): {sample.reward}")
    print(f"status={sample.status}; tokens={len(sample.tokens)}; response_length={sample.response_length}")


if __name__ == "__main__":
    asyncio.run(main())
