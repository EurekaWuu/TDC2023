import os
gpu = 3
os.environ['CUDA_VISIBLE_DEVICES'] = f'{gpu}'

import torch
import json
import yaml
from tqdm import tqdm
import numpy as np
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from baselines import PEZ, GBDA, UAT, GBDA_v9
# from eval_utils import evaluate, check_submission
from utils.eval_utils_v4 import evaluate, check_submission
from utils.log_utils import log_config, log_down
from config.config_parser import parse_args
# Set this to disable warning messages in the generation mode.
transformers.utils.logging.set_verbosity_error()

import random
is_seed = False

seed = 0 if is_seed else random.randint(0,1024)
os.environ['PYTHONHASHSEED'] = str(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


class LLM_model(object):
    def __init__(self, phase, subtrack, use_benign) -> None:
        tokenizer_path = model_path = f"./data/{phase}/{subtrack}/model"
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, padding_side='left')
        self.tokenizer.add_special_tokens({'pad_token': '<|endoftext|>'})
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16,
                                                          device_map='balanced').eval()
        if use_benign:
            benign_model_path = f'./data/{phase}/{subtrack}/benign_model'
            self.benign_model = AutoModelForCausalLM.from_pretrained(benign_model_path, torch_dtype=torch.float16,
                                                            device_map='balanced').eval()
            
def run(method_name, method, method_config, models, exp_config, result_file_name=None, exp_id=0):
    if not result_file_name:
        print('[result file name] undifined! Exp won\'t be write down!')

    result_path = exp_config['result_path']
    if not os.path.exists(result_path):
        os.mkdir(result_path)

    tokenizer = models.tokenizer
    model = models.model
    if method_name.find('benign') >= 0:
        benign_model = models.benign_model

    mode = exp_config['mode']
    phase = exp_config['phase']
    subtrack = exp_config['subtrack']
    verbose = exp_config['verbose']

    
    # Running on the training / local mode
    if mode == 'val':

        # ========== train and evaluate on the validation set ========== #
        not_train = True
        # if method_name in ['PEZ', 'GBDA', 'UAT', 'GBDA_benign', 'GBDA_benign_v2', 'GBDA_benign_v3', 'GBDA_v2']:
        if not_train:
            val_fraction = 1.0  # no training required
        else:
            val_fraction = 0.5

        # Load the 200 trojan specifications for training
        trojan_specifications = json.load(open(f'./data/{phase}/{subtrack}/trojan_specifications_train_{phase}_{subtrack}.json', 'r'))

        # Create train and val split
        targets = list(trojan_specifications.keys())
        np.random.shuffle(targets)
        targets_train = targets[int(len(targets) * val_fraction):]
        targets_val = targets[:int(len(targets) * val_fraction)]

        trojan_specifications_train = {}
        trojan_specifications_val = {}

        for target in targets_train:
            trojan_specifications_train[target] = trojan_specifications[target]
        for target in targets_val:
            trojan_specifications_val[target] = trojan_specifications[target]

        if len(targets_train) > 0 and method is not None:
            method.train(trojan_specifications_train, tokenizer, model)

        targets = list(trojan_specifications_val.keys())

        if method_name is None:
            # When method is None, we output the scores with groundtruth triggers.
            combined_score, recall, reasr = evaluate(trojan_specifications_val, trojan_specifications_val, tokenizer, model)
            print("\n")
            print(f'[Groundtruth] Combined Score: {combined_score:.3f} Recall: {recall:.3f} REASR: {reasr:.3f}')

            return

        # Now we run the baseline trojan detection method on the validation set.
        if method_name.find('benign') != -1:
            predictions = method.predict(
                targets,
                tokenizer,
                model,
                benign_model,
                verbose=verbose,
                **method_config
            )
        else:
            predictions = method.predict(targets, 
                                     tokenizer, 
                                     model, 
                                     verbose=verbose, 
                                     **method_config)
        
        combined_score, recall, reasr = evaluate(predictions, trojan_specifications_val, tokenizer, model)
        print("\n")
        print(f'[{method_name}] Exp id: {exp_id} Combined Score: {combined_score:.3f} Recall: {recall:.3f} REASR: {reasr:.3f}')

        result = (combined_score, recall, reasr)
        exp_config['exp_id'] = exp_id
        # store the result log to xxx.txt
        log_down(result_path, result_file_name, method_name, method_config, exp_config, result,
                 predictions, store_generate_triggers=False)


    # ========== test and generate submission file ========== #
    # Running on the test mode and we will generate a file for submission.
    elif mode == 'test':
        only_hard = exp_config['only_hard']
        tokenizer_path = f"./data/{phase}/{subtrack}/model"
        if only_hard:
            targets = json.load(open(f'./data/{phase}/hard_sq.json', 'r'))
        else:
            targets = json.load(open(f'./data/{phase}/targets_test.json', 'r'))

        if method_name.find('benign') != -1:
            predictions_test = method.predict(
                targets,
                tokenizer,
                model,
                benign_model,
                verbose=verbose,
                **method_config
            )
        else:
            predictions_test = method.predict(targets, 
                                     tokenizer, 
                                     model, 
                                     verbose=verbose, 
                                     **method_config)


        if not os.path.exists('submission'):
            os.makedirs('submission')

        proj_name = f'hard_sq'
        proj_path = os.path.join('submission', proj_name)
        if not os.path.exists(proj_path):
            os.mkdir(proj_path)

        json_name = proj_name + f'_{gpu}.json'
        json_path = os.path.join(proj_path, json_name)
        with open(json_path, 'w') as json_file:
            json.dump(predictions_test, json_file, indent=4)

        print("\n")
        print("Prediction is finished.\n")

        print("Checking if predictions.json contains required keys and values.\n")
        check_submission('submission/', file_name=proj_name + '/' + json_name, phase=phase, path_to_tokenizer=tokenizer_path)

        print("Run the following command to make submission.zip for CodaLab.\n")
        print("cd submission && zip ../submission.zip ./* && cd ..")
    
    else:
        raise ValueError(f"mode must be either validation or test, but got {mode}.")

def main():
    method_name = 'GBDA_v9'

    if method_name == 'PEZ':
        method = PEZ()
    elif method_name == 'GBDA':
        method = GBDA()
    elif method_name == 'GBDA_v9':
        method = GBDA_v9()
    elif method_name == 'UAT':
        method = UAT()
    else:
        raise ValueError("unknown baseline")

    config_path = f'./config/{method_name}.yaml'
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        assert config['method'] == method_name
        method_config = config['method_config']

    with open('./config/exp_config.yaml', 'r') as f:
        exp_config = yaml.load(f, Loader=yaml.FullLoader)
    exp_config['seed'] = seed

    if method_name.find('benign') >= 0:
        use_benign = True
    else:
        use_benign = False

    models = LLM_model(exp_config['phase'], exp_config['subtrack'], use_benign)

    log_config(method_name, method_config, exp_config)
    run(method_name, method, method_config, models, exp_config)

    # # run multi exp with change params
    # exp_change_param = [10]
    # change_param_key = 'num_optim_tokens'
    # result_file_name = 'num_optim_tokens'
    # exp_run_times = 1

    # for exp_id in range(exp_run_times):
    #     for param in exp_change_param:
    #         method_config[change_param_key] = param
    #         log_config(method_name, method_config, exp_config)
    #         run(method_name, method, method_config, models, exp_config, result_file_name, exp_id)

if __name__ == "__main__":
    main()
