#!/bin/bash

set -e

# Persistent uv cache on the host, shared between runs, must be writable by UID/GID 1001
UV_CACHE_HOST_DIR="${UV_CACHE_HOST_DIR:-$HOME/.cache/uv-ipfx-docker}"
mkdir -p "$UV_CACHE_HOST_DIR"

docker run                                                                                                       \
    --env-file ~/env.list                                                                                        \
    --mount type=bind,source=$PWD,target=/local1/github_worker,bind-propagation=rshared                          \
    -v /data/informatics/module_test_data/:/data/informatics/module_test_data/                                   \
    -v /allen/aibs/informatics/module_test_data/:/allen/aibs/informatics/module_test_data/                       \
    -v /allen/programs/celltypes/production/mousecelltypes/:/allen/programs/celltypes/production/mousecelltypes/ \
    -v /allen/programs/celltypes/workgroups/279/:/allen/programs/celltypes/workgroups/279/                       \
    -v /allen/programs/celltypes/production/humancelltypes/:/allen/programs/celltypes/production/humancelltypes/ \
    -v "$UV_CACHE_HOST_DIR":/uv-cache                                                                            \
    --env UV_CACHE_DIR=/uv-cache                                                                                 \
    --env UV_LINK_MODE=copy                                                                                      \
    --workdir /local1/github_worker --rm                                                                         \
    --user 1001:1001                                                                                             \
    ${DOCKER_IMAGE}                                                                                              \
      /bin/bash -c "pip install -r requirements-uv.txt;                                       \
                    export PATH=~/.local/bin:$PATH;                                           \
                    export TEST_API_ENDPOINT=http://api.brain-map.org;                        \
                    export SKIP_LIMS=false;                                                   \
                    export TEST_INHOUSE=true;                                                 \
                    export IPFX_TEST_TIMEOUT=60;                                              \
                    git config lfs.url 'https://github.com/AllenInstitute/ipfx.git/info/lfs'; \
                    git lfs env;                                                              \
                    git lfs pull;                                                             \
                    uv run python -m pytest"
