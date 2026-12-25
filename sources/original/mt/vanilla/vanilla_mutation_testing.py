import pickle
import tarfile

import numpy as np

from mt.mutation_testing import MutationTester


class VanillaMutationTesting(MutationTester):
    def __init__(self, model, test_inputs, test_outputs, mutants_archive_filename='mutants.tar.gz'):
        super().__init__(model, test_inputs, test_outputs, mutants_archive_filename)
        self._correct_o = self._original_predictions == test_outputs
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            mutation_points_dict = pickle.load(ar.extractfile(ar.getmember('mutation_points.dict')))
        self._num_total_mutants = len(mutation_points_dict)
        self._num_tested_mutants = self._num_total_mutants

    def _should_skip(self, mutation_uid):
        return False

    def _test_mutant(self, mutation_uid, mutant):
        mutant_predictions = np.argmax(mutant.predict(self._test_inputs, verbose=0), axis=1)
        mask = self._correct_o & (mutant_predictions != self._test_outputs)
        self._killed_classes_sum += len(np.unique(self._test_outputs[mask]))
        if np.any(mask):
            self._num_killed_mutants += 1
