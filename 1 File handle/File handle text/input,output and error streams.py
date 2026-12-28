# practicing with streams
import sys

sys.stdout.write("Enter the name of the file")
file = sys.stdin.readline()

with open(
    file.strip(),
) as F:
    for line in F:  # iterating over the file gives one line at a time
        print(line, end="")

sys.stderr.write("End of file reached")
