import os
import time
from argparse import ArgumentParser


if __name__ == '__main__':
    parser = ArgumentParser(prog='mure', description='Memoization-based lossless DNN mutation analysis')
    parser.add_argument('-g',
                        '--gpu-id',
                        dest='gpu_id',
                        help='GPU Id (default: -1)',
                        default='-1',
                        required=False)
    parser.add_argument('-t',
                        '--task-type',
                        dest='task_type',
                        help='Task type: ho-mg, mt-vanilla, mt-memo',
                        required=True)
    parser.add_argument('-mfn',
                        '--mutants-archive-filename',
                        dest='mutants_archive_filename',
                        help='Mutants archive filename (default: mutants.tar.gz)',
                        default='mutants.tar.gz',
                        required=False)
    parser.add_argument('-mtq',
                        '--mutant-quality-threshold',
                        dest='mutant_quality_threshold',
                        help='Mutant quality threshold (default: 0.1)',
                        default='0.1',
                        required=False)
    parser.add_argument('-m',
                        '--model-filename',
                        dest='model_filename',
                        help='Model filename (.keras file)',
                        required=True)
    parser.add_argument('-ti',
                        '--test-inputs-filename',
                        dest='test_inputs_filename',
                        help='Test inputs filename (default: test_inputs.npy)',
                        default='test_inputs.npy',
                        required=False)
    parser.add_argument('-to',
                        '--test-outputs-filename',
                        dest='test_outputs_filename',
                        help='Test outputs filename (default: test_outputs.npy)',
                        default='test_outputs.npy',
                        required=False)
    parser.add_argument('-mgsr',
                        '--mutant-generation-selection-ratio',
                        dest='mg_selection_ratio',
                        help='Mutant generation selection ratio; ignored when task-type != ho-mg (default: 0.01)',
                        default='0.01',
                        required=False)
    args = parser.parse_args()

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id

    from keras.models import load_model
    from mg.ho_mutant_generation import HOMutantGenerator
    from mt.vanilla.vanilla_mutation_testing import VanillaMutationTesting
    from mt.memo.memoized_mutation_testing import MemoizedMutationTester
    import numpy as np
    import tensorflow as tf
    import keras

    if int(args.gpu_id) >= 0:
        keras.utils.set_random_seed(42)
        tf.config.experimental.enable_op_determinism()

    print('Loading model...')
    model = load_model(args.model_filename)
    print('Done.')
    print('Loading test data...')
    test_inputs = np.load(args.test_inputs_filename)
    test_outputs = np.load(args.test_outputs_filename)
    print('Done.')
    time_elapsed = 0
    task_report_output = ''
    if args.task_type not in ['ho-mg', 'mt-vanilla', 'mt-memo']:
        raise ValueError('Unknown task type')
    if args.task_type == 'ho-mg':
        time_start = time.time()
        mg = HOMutantGenerator(model,
                               test_inputs,
                               test_outputs,
                               float(args.mg_selection_ratio),
                               float(args.mutant_quality_threshold),
                               args.mutants_archive_filename)
        mutators_stat, num_mutants = mg.generate_mutants()
        mg.close()
        time_elapsed = time.time() - time_start
        task_report_output = 'mutators_stat: %s, # mutants: %d' % (str(mutators_stat), num_mutants)
    else:
        with open('%s.csv' % args.task_type, 'a') as out_file:
            csv_record = ''
            if args.task_type == 'mt-vanilla':
                time_start = time.time()
                mt = VanillaMutationTesting(model, test_inputs, test_outputs, args.mutants_archive_filename)
                mt.do_mutation_testing()
                dm_mutation_score = mt.get_dm_mutation_score()
                classic_mutation_score = mt.get_classic_mutation_score()
                task_report_output = 'dm_mutation_score: %.4f, classic_mutation_score: %.4f' % (dm_mutation_score,
                                                                                                classic_mutation_score)
                time_elapsed = time.time() - time_start
                csv_record = '%d,%d,' % (mt.get_num_total_mutants(), mt.get_num_tested_mutants())
            elif args.task_type == 'mt-memo':
                time_start = time.time()
                mt = MemoizedMutationTester(model,
                                            test_inputs,
                                            test_outputs,
                                            args.mutants_archive_filename)
                mt.do_mutation_testing()
                dm_mutation_score = mt.get_dm_mutation_score()
                classic_mutation_score = mt.get_classic_mutation_score()
                chopping_time = mt.get_chopping_time()
                time_elapsed = time.time() - time_start
                task_report_output = 'dm_mutation_score: %.4f, classic_mutation_score: %.4f' % (dm_mutation_score,
                                                                                                classic_mutation_score)
                csv_record = '%d,%d,%.4f,' % (mt.get_num_total_mutants(), mt.get_num_tested_mutants(), chopping_time)
            csv_record += '%.4f,%.4f,%.4f\n' % (dm_mutation_score, classic_mutation_score, time_elapsed)
            out_file.write(csv_record)

    with open('run.log', 'a') as log_file:
        if task_report_output != '':
            task_report_output = ', ' + task_report_output
        log_file.write('task type: %s%s, time_elapsed: %d\n' % (args.task_type, task_report_output, time_elapsed))
