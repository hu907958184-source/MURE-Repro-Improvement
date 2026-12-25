import json
import pickle
import random
import tarfile
from io import BytesIO

import numpy as np
from keras.layers import Dense, Conv2D, LSTM
from tqdm import tqdm

from mg.util import model_accuracy, MutationUIDGenerator


class MutantGenerator:
    def __init__(self, model, test_input, test_output, threshold=0.1, mutants_filename='mutants.tar.gz'):
        self._model = model
        self._test_input = test_input
        self._test_output = test_output
        self._threshold = threshold
        self._mutants_file_name = mutants_filename
        self._mutable_layer_indexes = []
        self._num_neurons = 0
        for layer_index in range(0, len(model.layers)):
            layer = model.layers[layer_index]
            if isinstance(layer, Dense) or isinstance(layer, Conv2D) or isinstance(layer, LSTM):
                self._mutable_layer_indexes.append(layer_index)
                self._num_neurons += MutantGenerator._get_units(layer)
        self._mutation_points_dict = dict()
        self._archive = tarfile.open(mutants_filename, 'w:gz')

    def _submit_mutant(self, uid, mutated_layer_index, mutated_neuron_index):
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
        mutated_layer = self._model.layers[mutated_layer_index]
        self._mutation_points_dict[uid] = (mutated_layer_index,
                                           mutated_neuron_index,
                                           MutantGenerator._store_weights(mutated_layer, mutated_neuron_index))

    def close(self):
        bio = BytesIO()
        pickle.dump(self._mutation_points_dict, bio)  # noqa
        bio.seek(0)
        entry = tarfile.TarInfo(name='mutation_points.dict')
        entry.size = len(bio.getvalue())
        self._archive.addfile(entry, bio)
        self._archive.close()

    @staticmethod
    def _get_units(layer):
        if isinstance(layer, Dense) or isinstance(layer, Conv2D):
            return layer.get_weights()[0].shape[-1]
        elif isinstance(layer, LSTM):
            return layer.units
        else:
            raise ValueError('Unknown layer type')

    @staticmethod
    def _store_weights(target_layer, neuron_index):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            return w[0][..., neuron_index].copy(), w[1][neuron_index].copy()
        elif isinstance(target_layer, LSTM):
            input_kernel = w[0][:, neuron_index * 4: (neuron_index + 1) * 4].copy()
            forget_kernel = w[1][:, neuron_index * 4: (neuron_index + 1) * 4].copy()
            cell_kernel = w[1][:, neuron_index * 4: (neuron_index + 1) * 4].copy()
            output_kernel = w[1][:, neuron_index * 4: (neuron_index + 1) * 4].copy()
            input_bias = w[2][neuron_index * 4: (neuron_index + 1) * 4].copy()
            forget_bias = w[2][neuron_index * 4: (neuron_index + 1) * 4].copy()
            cell_bias = w[2][neuron_index * 4: (neuron_index + 1) * 4].copy()
            output_bias = w[2][neuron_index * 4: (neuron_index + 1) * 4].copy()
            return input_kernel, forget_kernel, cell_kernel, output_kernel, input_bias, forget_bias, cell_bias, output_bias
        else:
            raise ValueError('Unknown layer type')

    @staticmethod
    def _restore_weights(target_layer, neuron_index, weights):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            w[0][..., neuron_index] = weights[0]
            w[1][neuron_index] = weights[1]
        elif isinstance(target_layer, LSTM):
            w[0][:, neuron_index * 4: (neuron_index + 1) * 4] = weights[0]
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] = weights[1]
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] = weights[2]
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] = weights[3]
            w[2][neuron_index * 4: (neuron_index + 1) * 4] = weights[4]
            w[2][neuron_index * 4: (neuron_index + 1) * 4] = weights[5]
            w[2][neuron_index * 4: (neuron_index + 1) * 4] = weights[6]
            w[2][neuron_index * 4: (neuron_index + 1) * 4] = weights[7]
        else:
            raise ValueError('Unknown layer type')
        target_layer.set_weights(w)

    @staticmethod
    def _gaussian_fuzzing(target_layer, neuron_index, std_dev=0.5):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            w[0][..., neuron_index] += np.random.normal(0, std_dev,w[0][..., neuron_index].shape)
            w[1][neuron_index] += np.random.normal(0, std_dev, w[1][neuron_index].shape)
        elif isinstance(target_layer, LSTM):
            w[0][:, neuron_index * 4: (neuron_index + 1) * 4] += np.random.normal(0, std_dev,  w[0][:,neuron_index * 4: (neuron_index + 1) * 4].shape)
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] += np.random.normal(0, std_dev, w[1][ :, neuron_index * 4: (neuron_index + 1) * 4].shape)
            w[2][neuron_index * 4: (neuron_index + 1) * 4] += np.random.normal(0, std_dev, w[2][ neuron_index * 4: (neuron_index + 1) * 4].shape)
        else:
            raise ValueError('Unknown layer type')
        target_layer.set_weights(w)

    @staticmethod
    def _weight_shuffling(target_layer, neuron_index):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            np.random.shuffle(w[0][..., neuron_index])
        elif isinstance(target_layer, LSTM):
            np.random.shuffle(w[0][:, neuron_index * 4: (neuron_index + 1) * 4].flatten())
            np.random.shuffle(w[1][:, neuron_index * 4: (neuron_index + 1) * 4].flatten())
        else:
            raise ValueError('Unknown layer type')
        target_layer.set_weights(w)

    @staticmethod
    def _neuron_activation_inverse(target_layer, neuron_index):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            w[0][..., neuron_index] *= -1
            w[1][neuron_index] *= -1
        elif isinstance(target_layer, LSTM):
            w[0][:, neuron_index * 4: (neuron_index + 1) * 4] *= -1
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] *= -1
            w[2][neuron_index * 4: (neuron_index + 1) * 4] *= -1
        else:
            raise ValueError('Unknown layer type')
        target_layer.set_weights(w)

    @staticmethod
    def _neuron_effect_block(target_layer, neuron_index):
        w = target_layer.get_weights()
        if isinstance(target_layer, Dense) or isinstance(target_layer, Conv2D):
            w[0][..., neuron_index] = 0
            w[1][neuron_index] = 0
        elif isinstance(target_layer, LSTM):
            w[0][:, neuron_index * 4: (neuron_index + 1) * 4] = 0
            w[1][:, neuron_index * 4: (neuron_index + 1) * 4] = 0
            w[2][neuron_index * 4: (neuron_index + 1) * 4] = 0
        else:
            raise ValueError('Unknown layer type')
        target_layer.set_weights(w)

    def generate_mutants(self):
        if self._num_neurons == 0:
            raise ValueError('No neurons to mutate')
        print('Calculating original model accuracy...')
        acc = model_accuracy(self._model, self._test_input, self._test_output)
        acc_lb = acc * (1.0 - self._threshold)
        acc_ub = acc * (1.0 + self._threshold)
        print('Done.')
        progress_bar = tqdm(total=self._num_neurons, position=0, leave=True, desc="Generating Mutants")
        uid_gen = MutationUIDGenerator()
        num_mutants = 0
        mutators_stat = {'gf' : 0, 'nai' : 0, 'ws' : 0, 'neb' : 0}

        def should_count():
            return acc_lb <= model_accuracy(self._model, self._test_input, self._test_output) <= acc_ub

        while num_mutants < self._num_neurons:
            layer_index = random.randint(0, len(self._mutable_layer_indexes) - 1)
            layer_index = self._mutable_layer_indexes[layer_index]
            target_layer = self._model.layers[layer_index]
            neuron_index = random.randint(0, MutantGenerator._get_units(target_layer) - 1)
            original_weights = MutantGenerator._store_weights(target_layer, neuron_index)
            MutantGenerator._gaussian_fuzzing(target_layer, neuron_index)
            if should_count():
                self._submit_mutant(str(uid_gen.generate()), layer_index, neuron_index)
                progress_bar.update(1)
                mutators_stat['gf'] += 1
                num_mutants += 1
            MutantGenerator._restore_weights(target_layer, neuron_index, original_weights)
            if num_mutants == self._num_neurons:
                break
            MutantGenerator._weight_shuffling(target_layer, neuron_index)
            if should_count():
                self._submit_mutant(str(uid_gen.generate()), layer_index, neuron_index)
                progress_bar.update(1)
                mutators_stat['ws'] += 1
                num_mutants += 1
            MutantGenerator._restore_weights(target_layer, neuron_index, original_weights)
            if num_mutants == self._num_neurons:
                break
            MutantGenerator._neuron_activation_inverse(target_layer, neuron_index)
            if should_count():
                self._submit_mutant(str(uid_gen.generate()), layer_index, neuron_index)
                progress_bar.update(1)
                mutators_stat['nai'] += 1
                num_mutants += 1
            MutantGenerator._restore_weights(target_layer, neuron_index, original_weights)
            if num_mutants == self._num_neurons:
                break
            MutantGenerator._neuron_effect_block(target_layer, neuron_index)
            if should_count():
                self._submit_mutant(str(uid_gen.generate()), layer_index, neuron_index)
                progress_bar.update(1)
                mutators_stat['neb'] += 1
                num_mutants += 1
            MutantGenerator._restore_weights(target_layer, neuron_index, original_weights)
        progress_bar.close()
        return mutators_stat, num_mutants
