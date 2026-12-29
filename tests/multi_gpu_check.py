"""Inventory only by default. Explicit device selection runs a small same-mesh test."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def rows(option):
    output = command('nvidia-smi', option, '--format=csv,noheader,nounits')
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def inventory():
    print('host', socket.gethostname(), time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    print(command('nvidia-smi', '--query-gpu=index,uuid,name,pci.bus_id,memory.total,memory.used,'
                  'utilization.gpu,driver_version,compute_cap', '--format=csv'))
    print(command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv'))
    print(command('nvidia-smi','topo','-m'))
    if shutil.which('nvcc'):
        print(command('nvcc','--version'))
    else:
        print('nvcc not on PATH')


def available(devices):
    busy = {row[0] for row in rows('--query-compute-apps=gpu_uuid')}
    known = rows('--query-gpu=index,uuid,memory.used,utilization.gpu')
    idle = {int(i):uuid for i,uuid,used,load in known
            if uuid not in busy and int(used)<128 and int(load)==0}
    if len(devices)<2 or len(set(devices))!=len(devices) or not all(i in idle for i in devices):
        raise RuntimeError('select at least two distinct idle devices')
    ids = [idle[i] for i in devices]
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        allowed = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
        if not all(uuid in allowed for uuid in ids):
            raise RuntimeError('existing CUDA mask must explicitly allow all UUIDs')
    return ','.join(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices',type=int,nargs='+',metavar='GPU')
    parser.add_argument('--bin',type=Path,default=Path('build'))
    args = parser.parse_args()
    inventory()
    if args.devices is None:
        return
    mask = available(args.devices)
    time.sleep(2)
    if mask != available(args.devices):
        raise RuntimeError('device selection changed')
    print('checking devices',mask,flush=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=mask,CUDA_DEVICE_ORDER='PCI_BUS_ID')
    subprocess.run([args.bin/'multi_ibm_test'],check=True,env=env)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as error:
        sys.exit(str(error))
