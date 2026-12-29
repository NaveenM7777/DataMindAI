"""
In-memory storage for uploaded datasets and trained models.

Simple on purpose: it is lost when the server restarts. Later we can swap
this for files / a database without changing the API routes.
"""

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import pandas as pd

MAX_DATASETS = 20
MAX_MODELS = 20


@dataclass
class StoredDataset:

    dataset_id: str
    filename: str
    df: pd.DataFrame


@dataclass
class StoredModel:

    model_id: str
    dataset_id: str
    model: object
    meta: dict
    problem_type: str
    target: str
    best_model_name: str
    leaderboard: list
    metrics: dict
    rows_used: int


class Store:

    def __init__(self):

        self._datasets = OrderedDict()
        self._models = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def _new_id():

        return uuid.uuid4().hex[:12]

    def add_dataset(self, filename, df):

        with self._lock:

            dataset_id = self._new_id()

            self._datasets[dataset_id] = StoredDataset(dataset_id, filename, df)

            while len(self._datasets) > MAX_DATASETS:

                self._datasets.popitem(last=False)

            return dataset_id

    def get_dataset(self, dataset_id):

        with self._lock:

            return self._datasets[dataset_id]  # KeyError if unknown

    def add_model(self, **fields):

        with self._lock:

            model_id = self._new_id()

            self._models[model_id] = StoredModel(model_id=model_id, **fields)

            while len(self._models) > MAX_MODELS:

                self._models.popitem(last=False)

            return model_id

    def get_model(self, model_id):

        with self._lock:

            return self._models[model_id]  # KeyError if unknown

    def clear(self):

        with self._lock:

            self._datasets.clear()
            self._models.clear()


store = Store()
