"""Full RQ2 datasets, official architectures and natural mutant counts.

Original Mure algorithm code is not modified. Prediction outputs are retained
passively and hashed AFTER timing for independent consistency checking.
"""
import os
os.environ.update(TF_CPP_MIN_LOG_LEVEL='2', CUDA_VISIBLE_DEVICES='-1',
                  TF_NUM_INTRAOP_THREADS='4', TF_NUM_INTEROP_THREADS='2',
                  OMP_NUM_THREADS='4', TF_ENABLE_ONEDNN_OPTS='0')
import argparse
import json
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'official' / 'src'))
sys.path.insert(0, str(ROOT))
from dataset_io import DATASETS, load_data
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
sys.stderr.reconfigure(encoding='utf-8',errors='replace')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['train', 'generate', 'test'])
    parser.add_argument('--ratio', type=float, default=.01)
    parser.add_argument('--method', choices=['vanilla', 'memo'])
    parser.add_argument('--repeat', type=int, default=0)
    parser.add_argument('--model', choices=[family + '-' + dataset
                        for family in ('fcnn', 'lenet5') for dataset in DATASETS], required=True)
    parser.add_argument('--run-root', type=Path, default=ROOT,
                        help='Directory containing results for this run.')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--generation',type=int,default=0)
    args = parser.parse_args()
    import numpy as np
    import tensorflow as tf
    import keras
    mutation_seed = args.seed*10000 + args.generation*100 + round(args.ratio*100)
    keras.utils.set_random_seed(mutation_seed)
    family, dataset = args.model.split('-', 1)
    num_classes = DATASETS[dataset]['classes']
    out = args.run_root.resolve() / 'results' / args.model / ('seed_%d'%args.seed)
    out.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    data = load_data(dataset)
    dataset_sha256 = hashlib.sha256((ROOT / 'data' / (dataset + '.npz')).read_bytes()).hexdigest()
    modelpath = out / 'model.keras'
    if args.task == 'train':
        keras.utils.set_random_seed(args.seed)
        xtrain = np.expand_dims(data['x_train'], -1) / 255.
        xtest = np.expand_dims(data['x_test'], -1) / 255.
        ytrain = keras.utils.to_categorical(data['y_train'], num_classes)
        ytest = keras.utils.to_categorical(data['y_test'], num_classes)
        if family == 'fcnn':
            layers=[keras.Input(shape=(28,28,1)),keras.layers.Flatten(),
                keras.layers.Dense(50, activation='relu'),
                keras.layers.Dense(50, activation='relu'),
                keras.layers.Dense(50, activation='relu'),
                keras.layers.Dense(num_classes, activation='softmax')]
        else:
            layers=[keras.Input(shape=(28,28,1)),
                keras.layers.Conv2D(6,(5,5),strides=(1,1),activation='relu'),
                keras.layers.MaxPooling2D((2,2),strides=(2,2)),
                keras.layers.Conv2D(16,(5,5),strides=(1,1),activation='relu'),
                keras.layers.MaxPooling2D((2,2),strides=(2,2)),
                keras.layers.Flatten(),keras.layers.Dense(120,activation='relu'),
                keras.layers.Dense(84,activation='relu'),
                keras.layers.Dense(num_classes,activation='softmax')]
        model=keras.Sequential(layers)
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        model.fit(xtrain, ytrain, epochs=100, validation_split=.1, verbose=2,
                  callbacks=[keras.callbacks.CSVLogger(str(out / 'training_history.csv'))])
        loss, accuracy = model.evaluate(xtest, ytest, verbose=0)
        model.save(str(modelpath))
        train_used = int(len(xtrain) * .9)
        result = dict(model=args.model,parameters=model.count_params(), train_total=len(xtrain),
                      train_used=train_used, validation=len(xtrain)-train_used, test=len(xtest),
                      dataset=dataset, num_classes=num_classes,
                      model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
                      dataset_sha256=dataset_sha256,
                      epochs=100, seed=args.seed, accuracy=float(accuracy), loss=float(loss),
                      tensorflow=tf.__version__, keras=keras.__version__,
                      seconds=time.perf_counter()-started)
        (out / 'training.json').write_text(json.dumps(result, indent=2), encoding='utf8')
        print(json.dumps(result), flush=True)
        return
    model = keras.models.load_model(str(modelpath))
    model_sha256 = hashlib.sha256(modelpath.read_bytes()).hexdigest()
    x = np.expand_dims(data['x_test'],-1) / 255.
    y = data['y_test']
    target = out / ('generation_%02d'%args.generation) / ('ratio_%02d' % round(args.ratio*100))
    target.mkdir(parents=True,exist_ok=True)
    archive = str(target / 'mutants.tar.gz')
    if args.task == 'generate':
        from mg.ho_mutant_generation import HOMutantGenerator
        generator = HOMutantGenerator(model, x, y, args.ratio, .1, archive)
        stat, count = generator.generate_mutants()
        generator.close()
        result = dict(model=args.model,seed=args.seed,generation=args.generation,
                      mutation_seed=mutation_seed,ratio=args.ratio, mutants=count, mutators=stat,
                      archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                      dataset=dataset, test_count=len(y), num_classes=num_classes,
                      model_sha256=model_sha256, dataset_sha256=dataset_sha256,
                      seconds=time.perf_counter()-started)
        (target / 'generation.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    else:
        from mt.vanilla.vanilla_mutation_testing import VanillaMutationTesting
        from mt.memo.memoized_mutation_testing import MemoizedMutationTester
        tester_class = VanillaMutationTesting if args.method == 'vanilla' else MemoizedMutationTester
        # Passive audit: retain outputs of existing predict calls without changing
        # inputs, model execution, mutant order, grouping, or mutation scoring.
        predictions = {}
        active = [None]
        old_predict = keras.Model.predict
        old_test = tester_class._test_mutant
        def audited_predict(self, *a, **kw):
            value = old_predict(self, *a, **kw)
            if active[0] is not None:
                predictions[str(active[0])] = value
            return value
        def audited_test(self, uid, mutant):
            active[0] = uid
            try:
                return old_test(self, uid, mutant)
            finally:
                active[0] = None
        keras.Model.predict = audited_predict
        tester_class._test_mutant = audited_test
        t = time.perf_counter()
        tester = tester_class(model, x, y, archive)
        tester.do_mutation_testing()
        seconds = time.perf_counter()-t
        result = dict(model=args.model,seed=args.seed,generation=args.generation,
            ratio=args.ratio, method=args.method, repeat=args.repeat,
            mutants=tester.get_num_total_mutants(), tested=tester.get_num_tested_mutants(),
            dm_score=tester.get_dm_mutation_score(),
            classic_score=tester.get_classic_mutation_score(), seconds=seconds,
            dataset=dataset, test_count=len(y), num_classes=num_classes,
            model_sha256=model_sha256, dataset_sha256=dataset_sha256,
            archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
            chopping_seconds=tester.get_chopping_time() if args.method=='memo' else None)
        stem = '%s_%d' % (args.method, args.repeat)
        assert len(predictions)==result['mutants']==result['tested']
        audit={uid:dict(shape=list(value.shape),dtype=str(value.dtype),
                       sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest())
               for uid,value in predictions.items()}
        (target / (stem+'_audit.json')).write_text(json.dumps(audit,indent=2),encoding='utf8')
        np.savez_compressed(target / (stem+'_labels.npz'),
                            **{uid:value.argmax(1).astype(np.uint8) for uid,value in predictions.items()})
        # Write the completion marker last, so interrupted steps rerun safely.
        (target / (stem+'.json')).write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
