with open("happy.txt", "r") as F:
    # method 1
    for line in F:  # reads one line at a time, so large files do not fill the memory
        for word in line.split():
            print(word, "*", end="")
    print("\n")

    # method 2
    F.seek(0)
    for line in F:
        for word in line.split():
            print(word, "*", end="")
