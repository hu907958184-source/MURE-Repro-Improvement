import gc
import json
import time
import pickle
import tarfile
import numpy as np
from tqdm import tqdm
from keras import Model
from keras.layers import Input, Dense, Flatten
from keras.models import Sequential
from keras.models import model_from_json

from mt.mutation_testing import MutationTester


class MemoizedMutationTester(MutationTester):
    def __init__(self,
                 model,
                 test_inputs,
                 test_outputs,
                 mutants_archive_filename='mutants.tar.gz'):
        super().__init__(model, test_inputs, test_outputs, mutants_archive_filename)

        self._dep_graph = MemoizedMutationTester._get_dependence_graph(model)
        self._original_model = model
        self._layer_outputs = None
        self._required_input_indices = None
        self._correct_o = self._original_predictions == test_outputs
        self._chopping_time = 0

        mutation_points_dict = self._load_mutation_points()
        self._num_total_mutants = len(mutation_points_dict)
        self._num_tested_mutants = self._num_total_mutants

        self._mutant_clusters = {}
        self._layer_index_dict = {}
        num_layers = len(model.layers)
        for mutant_id, v in mutation_points_dict.items():
            if isinstance(v, list): # higher order mutation
                mutated_layer_idx = min([li for (li, _) in v])
            else: # first order mutation
                mutated_layer_idx, _, _ = v
            self._layer_index_dict[mutant_id] = mutated_layer_idx
            deps = {
                idx for li in range(mutated_layer_idx, num_layers)
                for idx in self._dep_graph[li]
                if idx < mutated_layer_idx
            }
            key = tuple(sorted(deps))
            self._mutant_clusters.setdefault(key, []).append(mutant_id)

    def _load_mutation_points(self):
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            return pickle.load(ar.extractfile(ar.getmember('mutation_points.dict')))

    @staticmethod
    def _get_dependence_graph(model):
        dep_graph = dict()
        if isinstance(model, Sequential):
            for idx in range(len(model.layers)):
                dep_graph[idx] = (idx - 1,)
        else:
            for idx, layer in enumerate(model.layers):
                deps = set()
                for node in layer._inbound_nodes:
                    for input_tensor in node.input_tensors:
                        inbound_layer = input_tensor._keras_history[0]
                        inbound_idx = model.layers.index(inbound_layer)
                        deps.add(inbound_idx)
                dep_graph[idx] = tuple(sorted(deps))
        return dep_graph

    def _instrument_original_model(self, probe_points):
        if isinstance(self._original_model, Sequential):
            if len(probe_points) != 1:
                raise ValueError('Exactly one probe point is allowed for Sequential models.')
            probe_point = probe_points[0]
            input_layer = Input(shape=self._test_inputs.shape[1:])
            if probe_point == -1:
                return Model(inputs=input_layer, outputs=input_layer)
            x = input_layer
            for idx, layer in enumerate(self._original_model.layers):
                x = layer(x)
                if idx == probe_point:
                    return Model(inputs=input_layer, outputs=x)
            raise ValueError('Probe point %d was not found in original model.' % probe_point)
        # functional models:
        if len(probe_points) == 0:
            raise ValueError('At least one probe point must be specified.')
        outputs = []
        for idx, layer in enumerate(self._original_model.layers):
            if idx in probe_points:
                outputs.append(layer.output)
        if len(outputs) != len(probe_points):
            raise ValueError('At least one probe point was not found in the original model.')
        return Model(inputs=self._original_model.input, outputs=outputs)

    def do_mutation_testing(self):
        gc.collect()
        progress_bar = tqdm(total=self._num_total_mutants,
                            position=0,
                            leave=True,
                            desc='Testing Mutants')
        with tarfile.open(self._mutants_archive_filename, 'r:gz') as ar:
            for deps, mutant_ids in self._mutant_clusters.items():
                self._required_input_indices = deps
                self._layer_outputs = None
                use_cache = self._should_use_cache(deps, len(mutant_ids))
                cache_setup_seconds = 0.0
                if use_cache:
                #计时开始
                    cache_start = time.perf_counter()

                    activation_model = self._instrument_original_model(deps)
                    outputs = activation_model.predict(self._test_inputs, verbose=0)
                    if isinstance(outputs, list):
                        self._layer_outputs = {deps[i]: outputs[i] for i in range(len(deps))}
                    else:
                        self._layer_outputs = {deps[0]: outputs}
                    #计时结束,计算建立缓存的时间
                    cache_setup_seconds = time.perf_counter() - cache_start
                #写到日志里
                print(
                    #缓存边界，这组变异体数量
                    f"boundary={deps}, mutants={len(mutant_ids)},"
                    #缓存耗时
                    f"cache_setup_seconds={cache_setup_seconds:.6f}",
                    flush=True,
                )
                #建立好的缓存跑一组变异体要多久，开始计时
                cache_run_start = time.perf_counter()

                for mutant_id in mutant_ids:
                    filename = '%s.info.json' % mutant_id
                    md = json.loads(ar.extractfile(ar.getmember(filename)).read().decode('utf-8'))
                    mutant_arch_filename = md['mutant_arch_filename']
                    mutant = model_from_json(ar.extractfile(ar.getmember(mutant_arch_filename)).read().decode('utf-8'))
                    mutant_weights_filename = md['mutant_weights_filename']
                    mutant.set_weights(pickle.load(ar.extractfile(ar.getmember(mutant_weights_filename))))
                    self._test_mutant(mutant_id, mutant)
                    progress_bar.update(1)

                #整组跑完，结束，开始算时间
                #整组时间
                cache_run_seconds = time.perf_counter() - cache_run_start
                #总耗时=建立缓存时间+测试整组时间
                cache_total_seconds = cache_setup_seconds + cache_run_seconds

                print(
                    f"boundary={deps},"
                    f"cache_run_seconds={cache_run_seconds:.6f},"
                    f"cache_total_seconds={cache_total_seconds:.6f}",
                    flush=True
                )

        progress_bar.close()

    def _should_skip(self, mutation_uid):
        raise ValueError('Not implemented.')

    def _chop_mutant(self, mutant, layer_index):
        time_start = time.time()
        if isinstance(mutant, Sequential):
            input_tensor = Input(shape=self._layer_outputs[self._required_input_indices[0]].shape[1:],
                                 name="dummy_input")
            x = input_tensor
            for layer in mutant.layers[layer_index:]:
                x = layer(x)
            chopped_model = Model(inputs=input_tensor, outputs=x)
            chopped_model.compile()
            self._chopping_time += time.time() - time_start
            return chopped_model
        # mutant is a functional model

        indices = list(self._required_input_indices)

        dummy_inputs = [
            Input(shape=self._layer_outputs[idx].shape[1:], name=f"dummy_input_{idx}")
            for idx in indices
        ]

        input_map = dict(zip(indices, dummy_inputs))

        past_layers = dict()

        for li in range(layer_index, len(mutant.layers)):
            layer = mutant.layers[li]
            inputs = []
            for idx in self._dep_graph[li]:
                if idx < layer_index:
                    inputs.append(input_map[idx])
                else:
                    inputs.append(past_layers[idx])
            x = layer(inputs if len(inputs) > 1 else inputs[0])
            past_layers[li] = x
        chopped_model = Model(inputs=dummy_inputs, outputs=x)
        chopped_model.compile()
        self._chopping_time += time.time() - time_start
        return chopped_model

    def _should_use_cache(self, deps, mutant_count):
        if not isinstance(self._original_model, Sequential) or len(deps) != 1:
            return True

        boundary = deps[0]
        if boundary < 0:
            return False

        prefix_layers = self._original_model.layers[:boundary + 1]
        prefix_work = 0

        for layer in prefix_layers:
            if isinstance(layer, Dense):
                input_units, output_units = layer.kernel.shape
                prefix_work += int(input_units) * int(output_units)
            elif not isinstance(layer, Flatten):
                return True

        activation_size = int(np.prod(prefix_layers[-1].output_shape[1:]))
        full_work = mutant_count * prefix_work
        cache_work = prefix_work + (mutant_count + 1) * activation_size
        return cache_work < full_work

    def _test_mutant(self, mutation_uid, mutant):
        #有缓存，从缓存位置开始跑；没缓存，从原始图片开始跑
        if self._layer_outputs is None:
            mutant_predictions = mutant.predict(self._test_inputs, verbose=0)
        else:
            mutated_layer_index = self._layer_index_dict[mutation_uid]
            chopped_model = self._chop_mutant(mutant, mutated_layer_index)

            if isinstance(mutant, Sequential):
                test_inputs = self._layer_outputs[self._required_input_indices[0]]
            else:
                test_inputs = [self._layer_outputs[i] for i in self._required_input_indices]

            mutant_predictions = chopped_model.predict(test_inputs, verbose=0)

        mutant_predictions = np.argmax(mutant_predictions, axis=1)
        mask = self._correct_o & (mutant_predictions != self._test_outputs)
        self._killed_classes_sum += len(np.unique(self._test_outputs[mask]))
        if np.any(mask):
            self._num_killed_mutants += 1

    def get_chopping_time(self):
        return self._chopping_time
