"""
Federated Learning module for RareOncoGraph.

Enables privacy-preserving multi-institutional rare cancer learning
through federated aggregation, differential privacy, secure aggregation,
and specialized handling for extreme class imbalance and non-IID data
distributions common in rare oncology research.
"""

from __future__ import annotations

from rareoncograph.federated.aggregator import FederatedAggregator
from rareoncograph.federated.audit import FederationAudit
from rareoncograph.federated.client import FederationClient
from rareoncograph.federated.communication import CommunicationManager
from rareoncograph.federated.heterogeneity import HeterogeneityHandler
from rareoncograph.federated.privacy import PrivacyEngine
from rareoncograph.federated.rare_cancer_fl import RareCancerFederatedLearner
from rareoncograph.federated.secure_aggregation import SecureAggregator
from rareoncograph.federated.server import FederationServer

__all__ = [
    "FederatedAggregator",
    "FederationAudit",
    "FederationClient",
    "CommunicationManager",
    "FederationServer",
    "HeterogeneityHandler",
    "PrivacyEngine",
    "RareCancerFederatedLearner",
    "SecureAggregator",
]
