"""
Minimal Poker44 SN126 miner — bypass del BaseMinerNeuron que tiene bugs de config+RPC.
Solo lo esencial:
- carga wallet, subtensor (usando network=finney directo, no config),
- construye metagraph con lite=True (evita WASM trap de get_neurons_full),
- sirve axon con forward que puntúa chunks con el LGBM.
"""

import argparse, os, sys, time, traceback
from pathlib import Path
from typing import List, Tuple

import numpy as np
import bittensor as bt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from predictor import Ensemble  # noqa: E402
from poker44.validator.synapse import DetectionSynapse  # noqa: E402
from poker44.utils.model_manifest import (  # noqa: E402
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)

MANIFEST_DEFAULTS = {
    "model_name": "aztecai-poker44-detector",
    "model_version": "0.1.0",
    "framework": "gradient-boosted-trees",
    "license": "MIT",
    "repo_url": "https://github.com/aztecai-ai/poker44-miner-teemo",
    "notes": "Bot-detection classifier trained on the public Poker44 benchmark.",
    "open_source": True,
    "inference_mode": "remote",
    "training_data_statement": (
        "Trained exclusively on the public Poker44 benchmark "
        "(api.poker44.net/api/v1/benchmark), split by sourceDate."
    ),
    "training_data_sources": ["https://api.poker44.net/api/v1/benchmark"],
    "private_data_attestation": "No training on validator-only evaluation data.",
    "private_artefacts": [
        "Feature extraction modules (private, run on-axon)",
        "Predictor / ensemble wrapper (private, run on-axon)",
        "Trained model artefact bot_detector.pkl (private, run on-axon)",
    ],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--netuid", type=int, default=126)
    p.add_argument("--network", type=str, default="finney")
    p.add_argument("--wallet.name", type=str, default="default", dest="wallet_name")
    p.add_argument("--wallet.hotkey", type=str, default="default", dest="wallet_hotkey")
    p.add_argument("--axon.port", type=int, default=8091, dest="axon_port")
    p.add_argument("--axon.external_ip", type=str, default=None, dest="axon_external_ip")
    p.add_argument("--allowed_validators", nargs="*", default=[],
                   help="Validator hotkeys allowed to query the miner.")
    p.add_argument("--sync_interval", type=int, default=300,
                   help="Seconds between metagraph resyncs.")
    return p.parse_args()


class Miner:
    def __init__(self, args):
        self.args = args
        self.predictor = Ensemble()
        bt.logging.info(f"🃏 Ensemble status: {self.predictor.status}")

        # Wallet
        self.wallet = bt.Wallet(name=args.wallet_name, hotkey=args.wallet_hotkey)
        bt.logging.info(f"Wallet loaded: hotkey={self.wallet.hotkey.ss58_address}")

        # Subtensor + metagraph
        self._connect_chain()

        # Registration check
        if self.wallet.hotkey.ss58_address not in self.metagraph.hotkeys:
            raise SystemExit(
                f"Hotkey {self.wallet.hotkey.ss58_address} NOT registered on SN{args.netuid}"
            )
        self.uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        bt.logging.info(f"UID = {self.uid}")

        # Manifest
        repo_root = HERE.parent
        self.model_manifest = build_local_model_manifest(
            repo_root=repo_root,
            implementation_files=[HERE / "poker44_miner_lite.py"],
            defaults=MANIFEST_DEFAULTS,
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        bt.logging.info(f"Manifest status: {self.manifest_compliance['status']}")

        # Axon
        self.axon = bt.Axon(
            wallet=self.wallet,
            port=args.axon_port,
            external_ip=args.axon_external_ip,
        )
        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist,
            priority_fn=self.priority,
        )
        bt.logging.info(f"Axon: {self.axon}")

    def _connect_chain(self):
        while True:
            try:
                self.subtensor = bt.Subtensor(network=self.args.network)
                self.metagraph = self.subtensor.metagraph(self.args.netuid, lite=True)
                bt.logging.info(f"Connected: {self.subtensor.chain_endpoint}, n={self.metagraph.n.item()}")
                return
            except Exception as e:
                bt.logging.warning(f"Chain init failed: {e}; retry in 10s")
                time.sleep(10)

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        chunks = synapse.chunks or []
        try:
            scores = self.predictor.predict(chunks) if chunks else []
        except Exception:
            bt.logging.error(f"Predict failed:\n{traceback.format_exc()}")
            scores = []
        if len(scores) != len(chunks):
            scores = [0.5] * len(chunks)
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(
            f"Scored {len(chunks)} chunks | mean={np.mean(scores) if scores else 0:.3f}"
        )
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        try:
            caller = synapse.dendrite.hotkey
        except Exception:
            return True, "no caller info"
        # Allow known validators
        if self.args.allowed_validators and caller not in self.args.allowed_validators:
            return True, f"not in allowed list"
        # Enforce that caller is registered
        if caller not in self.metagraph.hotkeys:
            return True, "caller unregistered"
        return False, "ok"

    async def priority(self, synapse: DetectionSynapse) -> float:
        try:
            caller = synapse.dendrite.hotkey
            uid = self.metagraph.hotkeys.index(caller)
            return float(self.metagraph.S[uid])
        except Exception:
            return 0.0

    def run(self):
        self.axon.serve(netuid=self.args.netuid, subtensor=self.subtensor)
        self.axon.start()
        bt.logging.info(
            f"Axon serving on {self.args.axon_external_ip or 'auto'}:{self.args.axon_port} "
            f"(netuid={self.args.netuid})"
        )
        while True:
            try:
                # Resync metagraph periodically to keep blacklist fresh
                self.metagraph = self.subtensor.metagraph(self.args.netuid, lite=True)
                inc = float(self.metagraph.I[self.uid])
                stake = float(self.metagraph.S[self.uid])
                bt.logging.info(
                    f"UID {self.uid} | incentive={inc:.6f} | stake={stake:.4f} | "
                    f"axon={self.metagraph.axons[self.uid].ip}:{self.metagraph.axons[self.uid].port}"
                )
            except Exception as e:
                bt.logging.warning(f"resync failed: {e}")
            time.sleep(self.args.sync_interval)


if __name__ == "__main__":
    args = parse_args()
    bt.logging.set_info()
    m = Miner(args)
    m.run()
