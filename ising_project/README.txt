Projekt do uruchamiania symulacji modelu Isinga z terminala.

Pliki:
- ising_numba.py   - funkcje symulacji, Numba, energia, magnetyzacja
- run_ising.py     - argparse, obsługa wyjątków, zapis wyników i animacja

Przykłady uruchomienia:
python run_ising.py
python run_ising.py --N 120 --M 1000 --beta 0.55 --B 0.1 --J 1.0
python run_ising.py --magnetization-file magnetization.csv
python run_ising.py --show-animation
python run_ising.py --animation-file ising.gif

Przykład błędu:
python run_ising.py --beta -1
