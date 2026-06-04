# Allows running this file directly, e.g. python experiments/check_dataset.py
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from src.utils import load_config, load_records_from_config
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/prcc_config.yaml'); args=ap.parse_args(); cfg=load_config(args.config)
    q=load_records_from_config(cfg,'query'); g=load_records_from_config(cfg,'gallery')
    print('Dataset:',cfg['dataset'].get('name')); print('Query images:',len(q)); print('Gallery images:',len(g)); print('Query IDs:',len(set(x.pid for x in q))); print('Gallery IDs:',len(set(x.pid for x in g))); print('Example query:',q[0]); print('Example gallery:',g[0])
if __name__=='__main__': main()
