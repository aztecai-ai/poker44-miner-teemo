# poker44-miner-teemo

Public reference for an [AztecAI](https://github.com/aztecai-ai) miner running on
**Bittensor Subnet 126 (Poker44)**.

This repository is published to satisfy the Poker44 model-manifest transparency
policy. It contains the axon runtime that receives `DetectionSynapse` requests
from validators and returns per-chunk risk scores. Feature engineering, model
weights and training pipeline are kept as **private artefacts** — they are
declared as such in the miner's model manifest.

## Inference contract

- **Input** — `DetectionSynapse.chunks`: `list[list[dict]]`. Each inner list is a
  sub-batch of poker hands following the Poker44 public benchmark payload
  schema (`metadata`, `players`, `streets`, `actions`, `outcome`).
- **Output** — `synapse.risk_scores`: `list[float]` in `[0, 1]`, one per
  sub-batch (probability that the batch was bot-generated). The miner also
  populates `synapse.predictions` (`list[bool]`, threshold 0.5) and
  `synapse.model_manifest`.

## Public runtime

```
neurons/
  poker44_miner_lite.py    # Axon entry point (bt.Axon + forward hook + manifest)
```

## Private artefacts (declared in manifest)

The following files are used at runtime on the axon but are **not** published in
this repository. Their presence, purpose and training-data provenance are
declared in `MANIFEST_DEFAULTS.private_artefacts` of the miner manifest and are
verifiable against the running axon.

- Feature extraction modules
- Predictor / ensemble wrapper
- Trained model artefact (`bot_detector.pkl`)

## Training data statement

Public Poker44 benchmark only, retrieved via
`GET https://api.poker44.net/api/v1/benchmark/chunks?sourceDate=YYYY-MM-DD`.
No validator-only evaluation data is used at training time.

## License

MIT — see `LICENSE`.
