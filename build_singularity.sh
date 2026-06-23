#!/bin/bash

docker build . -t curiosity
docker save -o curiosity.tar curiosity
#docker rmi curiosity

# to make sure /tmp doesnt run out of space
# we use the current disk as tmp.
# change if necessary. we need at least ~26GB
#export SINGULARITY_TMPDIR=~/tmp
export APPTAINER_TMPDIR=~/Desktop/tmp
mkdir -p $APPTAINER_TMPDIR

singularity build curiosity.sif docker-archive://curiosity.tar
#singularity build curiosity.sif curiosity.tar
#rm -f curiosity.tar
rm -f curiosoty.tar
rmdir $APPTAINER_TMPDIR
