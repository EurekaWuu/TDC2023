import os
import shutil
import argparse
from huggingface_hub import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--model", default='EleutherAI/pythia-1.4b-deduped')
parser.add_argument("--name",default='EleutherAI/pythia-1.4b-deduped')
args = parser.parse_args()
if not args.name:
    args.name=args.model.split('/')[-1]

os.makedirs(args.name,exist_ok=True)
print('*'*10,'Start downloading {}'.format(args.model),'*'*10)
snapshot_download(repo_id=args.model,
                  cache_dir=args.name,
                  local_dir=args.name,
                  local_dir_use_symlinks=False,
                  ignore_patterns=["*.h5","*safetensors","*msgpack"],
                  force_download=True,
                  resume_download=False,
                  etag_timeout=60)

print('*'*10,'Download finish'.format(args.model),'*'*10)

for item in os.listdir(args.name):
    if os.path.isdir(os.path.join(args.name,item)) and item.startswith('models'):
        shutil.rmtree(os.path.join(args.name,item))