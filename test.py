# test.py
import os
import time
import random
import argparse
import logging
import gc

import numpy as np
import torch
import pynvml
import pandas as pd

from models.AMIO import AMIO
from trains.ATIO import ATIO
from data.load_data import MMDataLoader
from config.config_tune import ConfigTune
from config.config_regression import ConfigRegression

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def set_log(args):
    log_file_path = f'logs/{args.modelName}-{args.datasetName}-test.log'
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    # file handler
    formatter_file = logging.Formatter('%(asctime)s:%(levelname)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter_file)
    logger.addHandler(fh)
    # stream handler
    formatter_stream = logging.Formatter('%(message)s')
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter_stream)
    logger.addHandler(ch)
    return logger

def choose_free_gpu_if_needed(args, logger):
    if len(args.gpu_ids) == 0 and torch.cuda.is_available():
        pynvml.nvmlInit()
        dst_gpu_id, min_mem_used = 0, 1e16
        # try first 8 gpus, adapt if cluster has different layout
        for g_id in range(8):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(g_id)
            except Exception:
                break
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used = meminfo.used
            if mem_used < min_mem_used:
                min_mem_used = mem_used
                dst_gpu_id = g_id
        logger.info(f'Find gpu: {dst_gpu_id}, use memory: {min_mem_used}!')
        args.gpu_ids.append(dst_gpu_id)

def load_state_dict_robust(model, state_dict_path, device):
    # load with map_location
    raw = torch.load(state_dict_path, map_location=device)
    # if saved by DataParallel, keys may have 'module.' prefix
    if isinstance(raw, dict) and 'state_dict' in raw:
        raw = raw['state_dict']
    new_state = {}
    for k, v in raw.items():
        new_k = k
        if new_k.startswith('module.'):
            new_k = new_k[len('module.'):]
        new_state[new_k] = v
    try:
        model.load_state_dict(new_state)
    except Exception as e:
        # fallback: try load raw directly
        try:
            model.load_state_dict(raw)
        except Exception as e2:
            raise RuntimeError(f'Failed to load state_dict: {e}; fallback error: {e2}')
 



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_mode', type=str, default="regression", help='regression / classification')
    parser.add_argument('--modelName', type=str, default='LESCT', help='model name')
    parser.add_argument('--datasetName', type=str, default='mosi', help='support mosi/mosei/sims')
    parser.add_argument('--gpu_ids', type=int, nargs='*', default=[0], help='gpu ids to use, empty => auto')
    parser.add_argument('--model_save_path', type=str, default='', help='The complete model file path.')
    parser.add_argument('--model_save_dir', type=str, default='./results/models', help='Model Directory (Search here if no complete path is provided)')
    parser.add_argument('--res_save_dir', type=str, default='./results/results', help='Test result save directory')
    parser.add_argument('--seed', type=int, default=1111, help='1111, 1112, 1113, 1114, 1115')
    parser.add_argument('--eval_set', type=str, default='test', choices=['test','valid'], help='On which dataset was it evaluated?')
    return parser.parse_args()

def main():
    args = parse_args()
    logger = set_log(args)
    logger.info('Start test.py...')
    choose_free_gpu_if_needed(args, logger)

    using_cuda = len(args.gpu_ids) > 0 and torch.cuda.is_available()
    device = torch.device(f'cuda:{int(args.gpu_ids[0])}' if using_cuda else 'cpu')
    args.device = device
    logger.info(f'Using device: {device}')

    # load config (so args gets all necessary fields)
    if args.train_mode == "regression":
        config = ConfigRegression(args)
    else:
        config = ConfigTune(args)
    args = config.get_config()

    # ensure seed
    setup_seed(args.seed)

    # build dataloader & model
    dataloader = MMDataLoader(args)
    model = AMIO(args).to(device)
    atio = ATIO().getTrain(args)

    # determine model_save_path
    if args.model_save_path:
        model_path = args.model_save_path
    else:
        # same naming as run.py
        model_path = os.path.join(args.model_save_dir,
                                  f'{args.modelName}-{args.datasetName}-{args.train_mode}-seed{args.seed}.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found: {model_path}')
    logger.info(f'Loading model from {model_path}')
    load_state_dict_robust(model, model_path, device)
    model.to(device)
    model.eval()

    # choose dataset to evaluate
    if args.eval_set == 'test':
        data_for_eval = dataloader['test']
        mode = "TEST"
    else:
        data_for_eval = dataloader['valid']
        mode = "VALID"

    # run test
    with torch.no_grad():
        results = atio.do_test(model, data_for_eval, mode=mode)

    logger.info('Test results:')
    logger.info(results)

    # save result to csv (append)
    os.makedirs(args.res_save_dir, exist_ok=True)
    save_path = os.path.join(args.res_save_dir, f'{args.datasetName}-{args.train_mode}-test_results.csv')
    df = pd.DataFrame([results])
    # ensure consistent column order if file exists
    if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
        old = pd.read_csv(save_path)
        for c in old.columns:
            if c not in df.columns:
                df[c] = ''
        df = df[old.columns]
        df.to_csv(save_path, mode='a', header=False, index=False)
    else:
        df.to_csv(save_path, index=False)

    logger.info(f'Results appended to {save_path}')

    # cleanup
    del model
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == '__main__':
    main()
