FROM nvidia/cuda:11.8.0-devel-ubuntu22.04
#FROM nvidia/cuda:12.9.1-devel-ubuntu22.04

ARG MY_UID=1000
ARG MY_GID=1000

# Set up environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

SHELL ["/bin/bash", "-c"]

# --- Create a non-root user with host's UID/GID ---
RUN groupadd -g ${MY_GID} user && \
    useradd -m -u ${MY_UID} -g ${MY_GID} -s /bin/bash user
    
RUN mkdir -p /workspace /opt/miniconda3 /datasets
RUN chown -R user:user /workspace /opt/miniconda3 /datasets

USER user

RUN mkdir -p ~/miniconda3
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
RUN bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
RUN rm ~/miniconda3/miniconda.sh
ENV PATH="/opt/miniconda3/bin:$PATH"

# Set the working directory
WORKDIR /workspace

# Install dependencies
#RUN source ~/miniconda3/bin/activate && conda init --all && \
#    conda create -n curiosity python=3.11
RUN source ~/miniconda3/bin/activate && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \ 
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \ 
    conda create -n curiosity python=3.10

COPY custom_trlx /workspace/custom_trlx
USER root
RUN chown -R user:user /workspace
USER user
RUN source ~/miniconda3/bin/activate && conda init --all && \
    conda activate curiosity && \
    cd custom_trlx && pip3 install --no-cache-dir -e .

COPY requirements.txt /workspace
USER root
RUN chown -R user:user /workspace
USER user
RUN source ~/miniconda3/bin/activate && conda init --all && \
    conda activate curiosity && \
    pip3 install --no-cache-dir -r requirements.txt

ENV PYTHONPATH=/workspace:$PYTHONPATH
