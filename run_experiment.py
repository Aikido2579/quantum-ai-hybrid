import subprocess, sys, os
def run(cmd):
    print('RUN:', cmd)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        print('Command failed:', cmd); sys.exit(r.returncode)

if __name__ == '__main__':
    # 1. preprocess (creates data/processed)
    run('python preprocess.py')
    # 2. baselines (uses data/processed)
    run('python baselines/train_baselines.py --processed_dir data/processed')
    # 3. quantum kernel demo (lightweight, no torch)
    run('python quantum/quantum_kernel.py')
    print('Experiment pipeline completed successfully.')
