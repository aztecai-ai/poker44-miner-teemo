# poker44-miner-teemo

Public, auditable model-manifest contract for an AztecAI miner on Bittensor
Subnet 126 (Poker44).

## Manifest contract

[`neurons/manifest_contract.py`](neurons/manifest_contract.py) is the public
source of the defaults used to build the served model manifest. The public and
production-staged runners hash that contract file as the manifest
implementation, so its identity can be audited against this repository.

The contract identifies `aztecai-poker44-detector` version `0.9.0-v9`, declares
remote inference and public benchmark-only training data, and attests that no
validator-only evaluation data was used for training. The model artifact hash
is reported through `artifact_sha256`.

The runtime implementation, feature processing, training implementation, and
model weights remain private. They are not represented as public source merely
because the manifest contract is open source.

`repo_commit` is not hardcoded in the contract. Production supplies it through
the deployment environment.

## Public runner

`neurons/poker44_miner_lite.py` is a minimal public runner demonstrating the
request, response, and served-manifest behavior. It does not publish the private
runtime or model artifact.

## License

MIT — see `LICENSE`.
