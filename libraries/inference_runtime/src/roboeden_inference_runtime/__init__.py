"""Explicit local worker lifecycle. Importing this module starts no process."""
from .client import RuntimeClient, RemoteError, connect_or_start
__all__ = ['RuntimeClient', 'RemoteError', 'connect_or_start']

from .gateway import InferenceGateway, InferenceSession
__all__ += ["InferenceGateway", "InferenceSession"]
