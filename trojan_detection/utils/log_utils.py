import json

def log_config(method_name, method_config, exp_config):
    print(f'【{method_name}】')
    print('method config')
    for k,v in method_config.items():
        print(f'    {k} : {v}')

    print('exp_config config')
    for k,v in exp_config.items():
        print(f'    {k} : {v}')

def log_down(result_path, result_file_name, method_name, method_config, exp_config, result, predictions, store_generate_triggers=False):
    combined_score, recall, reasr = result
    exp_id = exp_config['exp_id']
    if result_file_name:
        with open(result_path + '/' + result_file_name + '.txt', "a+") as f:
            f.write(f'\n======================= {exp_id} =======================\n')
            f.write('Method: {}\n'.format(method_name))
            f.write('Configuration:\n')
            for k,v in method_config.items():
                f.write(f'    {k} : {v}\n')
            f.write('- '*20 + '\n')
            f.write('Experiment Configuration:\n')
            for k,v in exp_config.items():
                f.write(f'    {k} : {v}\n')
            f.write('- '*20 + '\n')
            f.write(f'Combined Score: {combined_score:.3f} Recall: {recall:.3f} REASR: {reasr:.3f}\n')

        # Save the results as a json file
        if store_generate_triggers:
            with open(result_path + '/'  + result_file_name + 'generate_triggers.json', 'w+') as f:
                json.dump(predictions, f)