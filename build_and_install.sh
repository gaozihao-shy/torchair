#!/bin/bash

set -e
set -o pipefail

rm -rf build
mkdir build
cd build

if [ -n "$1" ]; then
  cmake -DTORCHAIR_INSTALL_DST=$1 ..
  pip3 install "protobuf >= 3.13, < 4"
else
  cmake ..
fi

make install_torchair -j8
