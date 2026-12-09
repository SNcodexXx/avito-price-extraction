import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description='Train and run the Avito price extractor.')
    parser.add_argument('data_dir', type=Path, help='Directory containing train.csv, val.csv, test.csv')
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    source_dir = Path(__file__).resolve().parent
    for name in ('train.csv', 'val.csv', 'test.csv'):
        if not (data_dir / name).is_file():
            parser.error(f'Missing file: {data_dir / name}')

    stages = [
        ('model.py', 'build'),
        ('train.py', 'val'),
        ('compose.py',),
        ('train.py', 'final'),
        ('compose.py', 'write'),
        ('verify.py',),
    ]
    for script, *options in stages:
        subprocess.run(
            [sys.executable, str(source_dir / script), *options],
            cwd=data_dir,
            check=True,
        )


if __name__ == '__main__':
    main()
