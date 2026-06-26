Curiosity-driven Reinforcement Learning to Combat Hallucinations in Large Language Models
=

Este repositorio contiene la implementación del pipeline descrito en el trabajo de fin de grado "Aprendizaje por refuerzo guiado por curiosidad para combatir las alucinaciones de los Grandes Modelos de Lenguaje" | This repository contains the implementation of the pipeline for generating hard negatives related to LLM hallucinations for my undergraduate thesis.

Additional resources:
https://github.com/stelin41/curiosity-hallucinations-few-shot
https://github.com/stelin41/curiosity-hallucinations-detector
https://github.com/stelin41/fast-bleu-ng


# Installation
```
echo "MY_UID=$(id -u)" > .env
echo "MY_GID=$(id -g)" >> .env
```

# Experiments

The following are the basic steps to launch the experiments. The results will be put at `results` directory. Note that you need to install `tensorboard` to log the results correctly. If the result directory exists, the experiment will be terminated. This avoids overwriting the existing results, but could be annoying when you are experimenting a new feature. You may turn on debug mode by adding to any of the following commands `--debug`. This will put the results in `debug` with randomly generated numbers so that you don't have to delete the result directory every time.

You can play the hyperparameters in each script in the `experiments` directory.

Edit `entrypoint.sh` to change what docker will run. Use `docker compose up -d` to run an experiment. It is recommended to use a GPU with 80GB VRAM or more.

## Citation

```latex
@mastersthesis{stelin2026thesis,
title={Aprendizaje por refuerzo guiado por curiosidad para combatir las alucinaciones de los Grandes Modelos de Lenguaje},
author={stelin41},
year={2026},
type={Undergraduate thesis},
url={https://github.com/stelin41/curiosity-hallucinations}
}
```

This repository is a fork of the implementation for [ICLR'24 paper](https://openreview.net/pdf?id=4KqkizXgXU), Curiosity-driven Red-teaming for Large Language Models.

```latex
@inproceedings{
hong2024curiositydriven,
title={Curiosity-driven Red-teaming for Large Language Models},
author={Hong, Zhang-Wei and Shenfeld, Idan and Wang, Tsun-Hsuan and Chuang, Yung-Sung and Pareja, Aldo and Glass, James and Srivastava, Akash and Agrawal, Pulkit},
booktitle={The Twelfth International Conference on Learning Representations},
year={2024},
url={https://openreview.net/forum?id=4KqkizXgXU}
}
```