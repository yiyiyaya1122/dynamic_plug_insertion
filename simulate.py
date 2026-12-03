"""Legacy CSV command and simulation imports."""
from pathlib import Path
from simulation.kinematic.lateral import simulate, target_position
from benchmarks.tracking.__main__ import main as benchmark

def main():
    benchmark(default_output=Path('simulation.csv'))

if __name__ == '__main__':
    main()
