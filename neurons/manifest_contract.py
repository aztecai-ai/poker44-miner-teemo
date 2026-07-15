"""Public, auditable defaults for the Poker44 served model manifest."""

MANIFEST_DEFAULTS = {
    "model_name": "aztecai-poker44-detector",
    "model_version": "0.9.0-v9",
    "framework": "stacked-tree-ensemble",
    "license": "MIT",
    "repo_url": "https://github.com/aztecai-ai/poker44-miner-teemo",
    "notes": "Remote bot-detection model for the public Poker44 benchmark.",
    "open_source": True,
    "inference_mode": "remote",
    "training_data_statement": (
        "Training data is limited to the public Poker44 benchmark."
    ),
    "training_data_sources": ["https://api.poker44.net/api/v1/benchmark"],
    "private_data_attestation": "No training on validator-only evaluation data.",
    "artifact_sha256": (
        "8165484585f78eb7938fa64dd9e82b63419006dad3c140cef28b7923364f35af"
    ),
}
