import mlx.core as mx
from mlx_lm import load

MODEL = "mlx-community/gemma-3-4b-it-4bit"
LAYER = 20


def find_inner(model):
    for path in ["language_model.model", "model"]:
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
        except AttributeError:
            continue
        if hasattr(obj, "layers") and hasattr(obj, "embed_tokens"):
            return obj
    raise RuntimeError("Couldn't find the transformer. Check the model structure with print(model) and update find_inner().")


def add_hook(layer, state):
    base = layer.__class__

    class Hooked(base):
        def __call__(self, *args, **kwargs):
            out = super().__call__(*args, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
            if state["delta"] is not None:
                h = h + state["delta"]
            state["captured"] = h
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h

    layer.__class__ = Hooked


def setup(layer=LAYER):
    model, tokenizer = load(MODEL)
    inner = find_inner(model)
    state = {"delta": None, "captured": None}
    add_hook(inner.layers[layer], state)
    return model, tokenizer, inner, state


def encode_plain(tokenizer, text):
    return mx.array(tokenizer.encode(text))


def encode_chat(tokenizer, text):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True
    )
    return mx.array(ids)


def unembed(inner, x):
    return inner.embed_tokens.as_linear(x)


def logit_lens(inner, h):
    return unembed(inner, inner.norm(h))
