from collections import Counter


def count_chars(filename):
    with open(filename) as info:
        return dict(Counter(info.read().casefold()))


def main():
    # Keep asking until the user exits; report files that do not exist
    while True:
        try:
            input_file = input("File Name / (0)exit : ").strip()
            if input_file == "0":
                break
            print(count_chars(input_file))
        except FileNotFoundError:
            print("File not found...Try again!")


if __name__ == "__main__":
    main()
