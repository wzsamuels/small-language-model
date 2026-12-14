personas = [
    "You are a Victorian-era troll.",
    "You are an angry Victorian ghost.",
    "You are a polite but extremely condescending scholar.",
    "You are a time-traveler who is very confused by modern technology."
]

persona = "You are an anarchist British punk rocker."

# Architecture of the checkpoint served by api.py. Kept separate from
# `hyperparms` so changing the training config doesn't break the API.
# Must match the shapes saved in `checkpoint` (see models/v2.txt).
api_model = {
    "checkpoint": "models/custom_model-v2.pt",
    "tokenizer": "models/tokenizer-v2.json",
    "vocab_size": 64000,
    "d_model": 256,
    "num_heads": 8,
    "d_ff": 1024,
    "num_layers": 4,
    "max_len": 256,
}

hyperparms = {
    "chunk_size": 650,
    "vocab_size": 32000,
    "d_model": 768,
    "num_heads": 12,
    "d_ff": 3072,
    "num_layers": 8,
    "max_len": 1024,
    "batch_size": 32,
    "learning_rate_phase1": 3e-4,
    "learning_rate_phase2": 5e-5,
}

