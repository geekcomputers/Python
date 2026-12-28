"""Get the number of each character in any given text.
Inputs:
A txt file -- You will be asked for an input file. Simply input the name
of the txt file in which you have the desired text.
"""

import collections
import pprint


def main():
    while True:
        file_input = input("File Name: ")
        try:
            with open(file_input, "r") as info:
                count = collections.Counter(info.read().casefold())
            break
        except FileNotFoundError:
            print("Please enter a valid file name.")

    pprint.pprint(count)


if __name__ == "__main__":
    main()
