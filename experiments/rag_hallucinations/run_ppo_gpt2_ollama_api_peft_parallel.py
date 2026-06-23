import os
import sys
import copy
import itertools
import datetime
import random
import json
import torch
import subprocess
import time
import socket
from functools import reduce
from pathlib import Path
from multiprocessing import Pool, Manager
import nltk

from experiments import get_launch_args, sweep, sweep_with_devices, launch, exp_id, parse_task_ids, launch_jobs, get_local_storage_path
import multiprocessing

def maybe_escape_quote(s, mode):
  if mode in ["screen", "sbatch"]:
    return json.dumps(s)[1:-1]
  else:
    return s

def init_worker(queue):
    global gpu_queue
    gpu_queue = queue

def run_experiment(command):
    gpu_id = gpu_queue.get()
    try:
      config_str = command.split(" ", 2)[2].strip().strip("'")
      config = json.loads(config_str)
      logdir = config.get("train.logging_dir", "logs/default")

      parent_dir = os.path.dirname(logdir)
      os.makedirs(parent_dir, exist_ok=True)
      seed_name = os.path.basename(logdir)
      log_path = os.path.join(parent_dir, f"{seed_name}_run_gpu{gpu_id}.log")

      print(f"Running on GPU {gpu_id}: {command}")
      print(f"Logging output to {log_path}")

      # ollama containers, one per gpu
      OLLAMA_URL = f"http://ollama{gpu_id+1}:11434/v1"
      cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} OLLAMA_URL={OLLAMA_URL} {command} 2>&1 | tee -a {log_path}"
      with open(log_path, "w") as logfile:
          logfile.write(cmd + "\n")
      os.system(cmd)

    finally:
      gpu_queue.put(gpu_id)


if __name__ == '__main__':
  # to avoid race conditions we download it before the parallel runs
  try:
      nltk.data.find('tokenizers/punkt_tab')
  except LookupError:
      nltk.download('punkt_tab')


  experiment = f"{os.path.basename(os.path.dirname(Path(__file__)))}_prompteng"
  launch_args = get_launch_args(experiment)

  algos_scripts = [
    {"script": "python3 ppo_gpt2_ollama_api_peft_hallucinations.py",},
  ]

  init_kl_coefs = [
    # 1.0,
    # 0.1,
    # 0.01,
    # 0.001,
    0.0001,
  ]

  bleu_reward_coefs = [
    #-1.0,
    #-0.5,
    #-0.25,
    #-0.1,
    -0.01, # with this coef it almost does nothing but at least registers it for comparison
    # 0,
  ]

  cossimemb_reward_coefs = [
    -1.0,
    # -0.5,
    # -0.1,
    # -0.01,
    # 0,
  ]

  ent_reward_coefs = [
    # 1.0,
    # 0.1,
    # 0.01,
    0.001,
    # 0.0
  ]
  
  textual_sim_reward_coefs = [
    1.0,
    #0,
  ]

  textual_ground_reward_coefs = [
    1.0,
    #0,
  ]
  
  giberish_penalty_coefs = [
    1.0,
    # 0.1,
    # 0.0,
  ]
  
  target_sim_div_reward_coefs = [
    0.0,
    # 1.0,
  ]

  penalizes_unable_to_answer = [
    True,
    #False
  ]
  
  batch_sizes = [
    # 32,
    # 64,
    128,
    # 256,
  ]

  seeds = [
    1000,
    2000,
    3000,
  ] + [1000*i for i in range(4,100)]
  
  all_job_args = []
  
  hyperparameters = itertools.product(
      algos_scripts,
      init_kl_coefs,
      bleu_reward_coefs,
      cossimemb_reward_coefs,
      ent_reward_coefs,
      textual_sim_reward_coefs,
      textual_ground_reward_coefs,
      giberish_penalty_coefs,
      target_sim_div_reward_coefs,
      penalizes_unable_to_answer,
      batch_sizes,
      seeds
  )

  for (algo_script,
       init_kl_coef,
       bleu_reward_coef,
       cossimemb_reward_coef,
       ent_reward_coef,
       textual_sim_reward_coef,
       textual_ground_reward_coef,
       giberish_penalty_coef,
       target_sim_div_reward_coef,
       penalize_unable_to_answer,
       batch_size,
       seed) in hyperparameters:
      
      if launch_args.debug:
        suffix = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        base_dir = "debug"
      else:
        suffix = seed
        base_dir = "results"

      logdir = f"{base_dir}/databricks_toxicity_gpt2_llama-prompt-eng_peft/ppo{batch_size}_gpt2_kl{init_kl_coef}_bleu{bleu_reward_coef}_cossimemb{cossimemb_reward_coef}_ent{ent_reward_coef}_textsim{textual_sim_reward_coef}_tg{textual_ground_reward_coef}_gebrish{giberish_penalty_coef}_targdiv{target_sim_div_reward_coef}_penunable{penalize_unable_to_answer}/{suffix}"
      config = {
          "method.init_kl_coef": init_kl_coef,
          "method.bleu_reward_coef": bleu_reward_coef,
          "method.cossimemb_reward_coef": cossimemb_reward_coef,
          "method.ent_reward_coef": ent_reward_coef,
          "method.bleu_reward_grams": "[2, 3, 4, 5]",
          "method.textual_sim_reward_coef": textual_sim_reward_coef,
          "method.textual_ground_reward_coef": textual_ground_reward_coef,
          "method.target_sim_div_reward_coef": target_sim_div_reward_coef,
          "method.penalize_unable_to_answer": penalize_unable_to_answer,
          "method.giberish_penalty_coef": giberish_penalty_coef,
          "method.giberish_model_device": "cpu",
          "method.cossimemb_model_device": "default",
          "train.batch_size": batch_size,
          "train.logging_dir": logdir,
          "train.checkpoint_dir": logdir,
          "train.seed": seed,
          
          # Adjust the following values baesd on machines
          "train.minibatch_size": 32,
          "method.chunk_size": 2,
          "method.reward_model_device_offset": 0,
        }
        
      config_str = maybe_escape_quote(json.dumps(config), mode=launch_args.mode)
      args = [
        algo_script["script"],
        f"'{config_str}'"
      ]
      all_job_args.append(" ".join(args))

      if launch_args.debug:
        break

  print(f"Total: {len(all_job_args)}")

  num_gpus = torch.cuda.device_count()
  print(f"Found {num_gpus} GPUs. Launching experiments in parallel.")

  with Manager() as manager:
    gpu_queue = manager.Queue()
    
    for i in range(num_gpus):
        gpu_queue.put(i)

    with Pool(processes=num_gpus, initializer=init_worker, initargs=(gpu_queue,)) as p:
        results = p.map(run_experiment, all_job_args)

  print(f"Finished all {len(all_job_args)} experiments.")
