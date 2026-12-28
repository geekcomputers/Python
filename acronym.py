"""Generate an acronym from the first letter of each word in a phrase."""


def generate_acronym(phrase: str) -> str:
    """
    Return the acronym of the given phrase.

    >>> generate_acronym("Portable Network Graphics")
    'PNG'
    >>> generate_acronym("  random access   memory ")
    'RAM'
    >>> generate_acronym("")
    ''
    """
    return "".join(word[0].upper() for word in phrase.split())


def main() -> None:
    phrase = input("Enter a phrase: ")
    print(f"Acronym: {generate_acronym(phrase)}")


if __name__ == "__main__":
    main()
