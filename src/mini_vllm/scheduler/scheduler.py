"""Selects waiting and running sequences for each model step."""


class Scheduler:
    """Start with FIFO scheduling; continuous batching comes later."""
