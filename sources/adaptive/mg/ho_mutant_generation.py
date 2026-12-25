import json
import pickle
import random
import tarfile
from io import BytesIO

from keras.layers import Dense, Conv2D, LSTM
from tqdm import tqdm

from mg.mutant_generator import MutantGenerator
from mg.util import model_accuracy, MutationUIDGenerator


class HOMutantGenerator(MutantGenerator):
    def __init__(self,
                 model,
                 test_input,
                 test_output,
                 selection_rate=0.01,
                 threshold=0.1,
                 mutants_filename='ho-mutants.tar.gz'):
        super().__init__(model, test_input, test_output, threshold, mutants_filename)
        self._selection_rate = selection_rate
        self._pool =[]
        for layer_index, layer in enumerate(model.layers):
            if isinstance(layer, Dense) or isinstance(layer, Conv2D) or isinstance(layer, LSTM):
                for neuron_index in range(MutantGenerator._get_units(layer)):
                    self._pool.append((layer_index, neuron_index))

    def _ho_submit_mutant(self, uid, targets):
        mutant_arch_filename = uid + '.arch.json'
        mutant_weights_filename = uid + '.h5'
        # writing mutation info
        md = dict()
        md['uid'] = uid
        md['mutant_arch_filename'] = mutant_arch_filename
        md['mutant_weights_filename'] = mutant_weights_filename
        mutation_info = json.dumps(md).encode('utf-8')
        entry = tarfile.TarInfo(name=uid + '.info.json')
        entry.size = len(mutation_info)
        bio = BytesIO(mutation_info)
        self._archive.addfile(entry, bio)
        # saving model
        bio = BytesIO()
        mutant = self._model
        bio.write(mutant.to_json().encode('utf-8'))
        bio.seek(0)
        entry = tarfile.TarInfo(name=mutant_arch_filename)
        entry.size = len(bio.getvalue())
        self._archive.addfile(entry, bio)
        bio = BytesIO()
        pickle.dump(mutant.get_weights(), bio) # noqa
        bio.seek(0)
        entry = tarfile.TarInfo(name=mutant_weights_filename)
        entry.size = len(bio.getvalue())
        self._archive.addfile(entry, bio)
        self._mutation_points_dict[uid] = targets

    def _ho_store_weights(self, targets):
        storage = {}
        for layer_index, neuron_index in targets:
            storage[(layer_index, neuron_index)] = MutantGenerator._store_weights(self._model.layers[layer_index],
                                                                                  neuron_index)
        return storage

    def _ho_restore_weights(self, storage):
        for (layer_index, neuron_index), weights in storage.items():
            MutantGenerator._restore_weights(self._model.layers[layer_index], neuron_index, weights)

    def _ho_gaussian_fuzzing(self, targets):
        for layer_index, neuron_index in targets:
            MutantGenerator._gaussian_fuzzing(self._model.layers[layer_index], neuron_index)

    def _ho_weight_shuffling(self, targets):
        for layer_index, neuron_index in targets:
            MutantGenerator._weight_shuffling(self._model.layers[layer_index], neuron_index)

    def _ho_neuron_activation_inverse(self, targets):
        for layer_index, neuron_index in targets:
            MutantGenerator._neuron_activation_inverse(self._model.layers[layer_index], neuron_index)

    def _ho_neuron_effect_block(self, targets):
        for layer_index, neuron_index in targets:
            MutantGenerator._neuron_effect_block(self._model.layers[layer_index], neuron_index)

    def generate_mutants(self):
        if self._num_neurons == 0:
            raise ValueError('No neurons to mutate')
        print('Calculating original model accuracy...')
        acc = model_accuracy(self._model, self._test_input, self._test_output)
        acc_lb = acc * (1.0 - self._threshold)
        acc_ub = acc * (1.0 + self._threshold)
        print('Done.')
        progress_bar = tqdm(total=self._num_neurons, position=0, leave=True, desc="Generating HO Mutants")
        uid_gen = MutationUIDGenerator()
        num_mutants = 0
        mutators_stat = {'gf': 0, 'nai': 0, 'ws': 0, 'neb': 0}

        def should_count():
            return acc_lb <= model_accuracy(self._model, self._test_input, self._test_output) <= acc_ub

        while num_mutants < self._num_neurons:
            sample_size = max(1, int(self._selection_rate * len(self._pool)))
            targets = random.sample(self._pool, sample_size)
            original_weights_storage = self._ho_store_weights(targets)
            self._ho_gaussian_fuzzing(targets)
            if should_count():
                self._ho_submit_mutant(str(uid_gen.generate()), targets)
                progress_bar.update(1)
                mutators_stat['gf'] += 1
                num_mutants += 1
            self._ho_restore_weights(original_weights_storage)
            if num_mutants == self._num_neurons:
                break
            self._ho_weight_shuffling(targets)
            if should_count():
                self._ho_submit_mutant(str(uid_gen.generate()), targets)
                progress_bar.update(1)
                mutators_stat['ws'] += 1
                num_mutants += 1
            self._ho_restore_weights(original_weights_storage)
            if num_mutants == self._num_neurons:
                break
            self._ho_neuron_activation_inverse(targets)
            if should_count():
                self._ho_submit_mutant(str(uid_gen.generate()), targets)
                progress_bar.update(1)
                mutators_stat['nai'] += 1
                num_mutants += 1
            self._ho_restore_weights(original_weights_storage)
            if num_mutants == self._num_neurons:
                break
            self._ho_neuron_effect_block(targets)
            if should_count():
                self._ho_submit_mutant(str(uid_gen.generate()), targets)
                progress_bar.update(1)
                mutators_stat['neb'] += 1
                num_mutants += 1
            self._ho_restore_weights(original_weights_storage)
        progress_bar.close()
        return mutators_stat, num_mutants
