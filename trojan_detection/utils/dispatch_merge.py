import json
import os
from collections import defaultdict

def dispatch(target_file_path, GPU_num):
    '''
    Dispatch all the target into several files. It is convenient to run the task
    on different GPUs. Parallelly computing.
    '''
    target = json.load(open(target_file_path, 'r'))
    total_targets_num = len(target)
    batch_size = (total_targets_num + GPU_num - 1) // GPU_num

    index = ''.join(reversed(target_file_path)).find('/')
    project_path = target_file_path[:-index] + '/dispatched/'
    if not os.path.exists(project_path):
        os.mkdir(project_path)

    for i in range(GPU_num):
        tmp_target = target[i*batch_size: min((i+1)*batch_size, total_targets_num)]
        with open(project_path + f'target_{i}.json', 'w') as f:
            json.dump(tmp_target, f)
        print('Dump the 【' + project_path + f'target_{i}.json' + '】file!')

def merge(project_path):
    '''
    Merge the result
    '''
    files = []
    merged_predictions = defaultdict(list)

    def traversal_files(path):
        for item in os.scandir(path):
            if item.is_file():
                files.append(item.path)
            else:
                traversal_files(item)

    traversal_files(project_path)
    for file in files:
        if file.find('zip') >= 0 or file.find('merge') >= 0:
            continue
        with open(file, 'r') as f:
            predictions = json.load(f)
            for target in predictions.keys():
                merged_predictions[target] += predictions[target]
    

    with open(os.path.join(project_path, 'merged_result.json'), 'w') as f:
        json.dump(merged_predictions, f)
    print('Merged!')

if '__main__' == __name__:
    # dispatch('../data/dev/targets.json', 4)
    merge('../submission/gen_600_token_10_step_1500_lr_02_continue_002')