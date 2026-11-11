"""HAPC: History-Aware Prefix Compression for shared-prefix KV caches.

Model-independent parts (data loading, question streams, history scoring,
metrics) import only numpy. Model-side parts (attention collection, KVPress
presses, experiment runner) need torch, transformers and kvpress and are
imported lazily from their own modules.
"""

__version__ = "0.1.0"
