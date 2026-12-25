import gc
import json
import pickle
import tarfile

import numpy as np
from keras.models import model_from_json
from tqdm import tqdm


class MutationTester:
    def __init__(self, model, test_inputs, test_outputs, mutants_archive_filename='mutants.tar.gz'):
        model_outputs = model.predict(test_inputs, verbose=0)
        self._original_model_outputs = model_outputs
        self._original_predictions = np.argmax(model_outputs, axis=1)
        self._num_classes = model_outputs.shape[-1]
        self._mutants_archive_filename = mutants_archive_filename
        self._test_inputs = test_inputs
        self._test_outputs = test_outputs
        self._num_killed_mutants = 0
        self._killed_classes_sum = 0
        self._num_tested_mutants = 0
        self._num_total_mutants = 0

    def get_num_tested_mutants(self):
        return self._num_tested_mutants

    def get_num_total_mutants(self):
        return self._num_total_mutants

    def get_dm_mutation_score(self):
        return float(self._killed_classes_sum) / (self._num_total_mutants * self._num_classes)

    def get_classic_mutation_score(self):
        return float(self._num_killed_mutants) / self._num_total_mutants

    def _should_skip(self, mutation_uid):
        pass

    def _test_mutant(self, mutation_uid, mutant):
        pass

    def do_mutation_testing(self):
        gc.collect()  # clean up before heavy lifting!
        progress_bar = tqdm(total=self._num_tested_mutants,
                            position=0,
                            leave=True,
                            desc='Testing Mutants')
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            filenames = [filename for filename in ar.getnames() if filename.endswith('.info.json')]
            for filename in filenames:
                md = json.loads(ar.extractfile(ar.getmember(filename)).read().decode('utf-8'))
                if self._should_skip(md['uid']):
                    continue
                mutant_arch_filename = md['mutant_arch_filename']
                mutant = model_from_json(ar.extractfile(ar.getmember(mutant_arch_filename)).read().decode('utf-8'))
                mutant_weights_filename = md['mutant_weights_filename']
                mutant.set_weights(pickle.load(ar.extractfile(ar.getmember(mutant_weights_filename))))
                self._test_mutant(md['uid'], mutant)
                progress_bar.update(1)
        progress_bar.close()
