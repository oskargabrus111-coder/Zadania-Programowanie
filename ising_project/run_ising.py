import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from ising_numba import simulate, validate_parameters


def parse_arguments():
    parser = argparse.ArgumentParser(description='Symulacja Monte Carlo modelu Isinga.')

    parser.add_argument('--N', type=int, default=100, help='rozmiar siatki, domyślnie 100')
    parser.add_argument('--M', type=int, default=500, help='liczba makrokroków, domyślnie 500')
    parser.add_argument('--beta', type=float, default=0.4, help='parametr beta, domyślnie 0.4')
    parser.add_argument('--B', type=float, default=0.0, help='pole zewnętrzne, domyślnie 0.0')
    parser.add_argument('--J', type=float, default=1.0, help='stała oddziaływania, domyślnie 1.0')
    parser.add_argument('--magnetization-file', type=str, default=None, help='plik do zapisu magnetyzacji')
    parser.add_argument('--show-animation', action="store_true", help='wyświetla animację')
    parser.add_argument('--animation-file', type=str, default=None, help='plik do zapisu animacji, np. ising.gif albo ising.mp4')

    return parser.parse_args()


def save_magnetization(filename, magnetizations):
    data = np.column_stack((np.arange(len(magnetizations)), magnetizations))
    np.savetxt(filename, data, delimiter=',', header='step,magnetization', comments='')


def create_animation(states):
    fig = plt.figure(figsize=(4, 4))
    plt.axis('off')
    im = plt.imshow(states[0])

    def update(i):
        im.set_data(states[i])
        return [im]

    return fig, FuncAnimation(fig, update, frames=len(states), interval=20, blit=True)


def main():
    args = parse_arguments()

    try:
        validate_parameters(args.N, args.M, args.beta)

        magnetizations, energies, states = simulate(
            N=args.N,
            M=args.M,
            beta=args.beta,
            J=args.J,
            B=args.B,
        )

        print('Symulacja zakończona poprawnie.')
        print(f'Końcowa magnetyzacja: {magnetizations[-1]:.6f}')
        print(f'Końcowa energia: {energies[-1]:.6f}')

        if args.magnetization_file is not None:
            save_magnetization(args.magnetization_file, magnetizations)
            print(f'Zapisano magnetyzację do pliku: {args.magnetization_file}')

        if args.show_animation or args.animation_file is not None:
            fig, ani = create_animation(states)

            if args.animation_file is not None:
                ani.save(args.animation_file)
                print(f'Zapisano animację do pliku: {args.animation_file}')

            if args.show_animation:
                plt.show()
            else:
                plt.close(fig)

    except ValueError as error:
        print(f'Błąd danych wejściowych: {error}', file=sys.stderr)
        sys.exit(1)
    except OSError as error:
        print(f'Błąd pliku: {error}', file=sys.stderr)
        sys.exit(1)
    except RuntimeError as error:
        print(f'Błąd wykonania programu: {error}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
